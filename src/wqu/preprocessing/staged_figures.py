"""Figure images computed in stages, as in the preprocessing of Shalabi et al. (2026), every stage saved.

The preprocessing script of Shalabi et al. saves the ObsPy figure of each component as a 640 x 480
TIFF file; their thesis then describes cropping the axes and the title, resizing to 540 x 540 with the
LANCZOS filter and saving the images as PNG; their training code converts the PNG to grey levels,
reduces it to 64 x 64 and divides by 255 when it loads it. This module follows the same stages and
saves the output of every one, so that a change to a later step, to the order of the steps or a new
step does not redraw the figures:

1. **figures** (slow): the whole ObsPy figure of each component, saved as an RGBA TIFF with lossless (deflate) compression
   ``figures/<record>_<component>.tiff`` (no file for a component without figure); ``figures.csv``
   lists the records drawn, with the sampling rate and which components have a figure.
2. **image steps** (fast): cropping to a fixed pixel box, resizing with a filter, conversion to grey
   levels, applied in the order given. The output of every step is saved in a folder named after the
   steps applied so far, e.g. ``figures/crop80-59-575-426/lanczos540x540/grey/bilinear64x64``: chains
   that start with the same steps share their outputs, and a step already computed is not computed again.
   The outputs are saved as TIFF up to the step given by ``png_from_step`` and as PNG from that step on
   (the conversion to PNG of Shalabi et al. comes after the LANCZOS resizing). Both formats are lossless
   (the TIFF files are compressed with deflate, as the PNG files): the place of the conversion and the
   compression do not change the pixels. TIFF files written without compression are read as well.
3. **arrays**: the images of the last step read back and divided by 255 (the normalization, done when the
   images are loaded, as ``ToTensor`` in their code), rows flipped so that row 0 holds the lowest
   frequency, as in the feature files of the project.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from wqu.config import ObspySpectrogramConfig, PreprocessingConfig
from wqu.preprocessing.obspy_features import image_mapper
from wqu.preprocessing.obspy_figure import (
    GREY_LEVELS,
    MIN_WINDOWS,
    data_area,
    draw_spectrogram_figure,
    window_count,
)
from wqu.preprocessing.obspy_spectrogram import ORIGINAL_SAMPLING_RATE_COLUMN, transformed_segments

FIGURES_FOLDER = "figures"
FIGURES_TABLE = "figures.csv"
TIFF_SUFFIX = ".tiff"
PNG_SUFFIX = ".png"
# Lossless compression of the TIFF files (the PNG files are always compressed with deflate).
TIFF_COMPRESSION = "tiff_deflate"
SAMPLING_RATE_COLUMN = "figure_sampling_rate_hz"
HAS_FIGURE_COLUMN_FORMAT = "has_figure_{}"
CROP_OPERATION = "crop"
GREY_OPERATION = "grey"
RESIZE_OPERATION = "resize"
GREY_MODE = "L"
RESAMPLING_FILTERS: dict[str, Image.Resampling] = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}
# Synthetic component drawn once to find the data area of the figures (its position depends only on the figure).
BOX_PROBE_RATE_HZ = 100.0
BOX_PROBE_SECONDS = 60.0
BOX_PROBE_SEED = 0


@dataclass(frozen=True)
class ImageStep:
    """One image step: crop to a pixel box, resize with a filter, or convert to grey levels.

    Attributes:
        operation: ``crop``, ``resize`` or ``grey``.
        box: Pixel box (left, top, right, bottom) of ``crop``, right and bottom excluded.
        width: Width in pixels (``resize``).
        height: Height in pixels (``resize``).
        resampling: Filter of ``resize``, a key of ``RESAMPLING_FILTERS``.
    """

    operation: str
    box: tuple[int, int, int, int] | None = None
    width: int | None = None
    height: int | None = None
    resampling: str | None = None

    def __post_init__(self) -> None:
        """Check the fields of the operation.

        Raises:
            ValueError: If the operation is unknown or its fields are missing or invalid.
        """
        if self.operation == GREY_OPERATION:
            return
        if self.operation == CROP_OPERATION:
            if self.box is None or len(self.box) != 4 or self.box[0] >= self.box[2] or self.box[1] >= self.box[3]:
                raise ValueError(f"A crop step needs a box (left, top, right, bottom) with left < right and top < bottom; "
                                 f"got {self.box}.")
            return
        if self.operation != RESIZE_OPERATION:
            raise ValueError(f"Unknown image step {self.operation!r}: use {CROP_OPERATION!r}, {RESIZE_OPERATION!r} "
                             f"or {GREY_OPERATION!r}.")
        if self.resampling not in RESAMPLING_FILTERS or not self.width or not self.height or min(self.width, self.height) <= 0:
            raise ValueError(f"A resize step needs a positive width and height and a filter among "
                             f"{sorted(RESAMPLING_FILTERS)}; got {self}.")

    @property
    def folder_name(self) -> str:
        """Folder of the outputs of the step, e.g. ``crop80-59-575-426``, ``lanczos540x540`` or ``grey``."""
        if self.operation == GREY_OPERATION:
            return GREY_OPERATION
        if self.operation == CROP_OPERATION:
            return CROP_OPERATION + "-".join(str(value) for value in self.box)
        return f"{self.resampling}{self.width}x{self.height}"

    def apply(self, image: Image.Image) -> Image.Image:
        """Apply the step to an image.

        Args:
            image: PIL image.

        Returns:
            Transformed image.
        """
        if self.operation == GREY_OPERATION:
            return image.convert(GREY_MODE)
        if self.operation == CROP_OPERATION:
            return image.crop(self.box)
        return image.resize((self.width, self.height), resample=RESAMPLING_FILTERS[self.resampling])


def crop(box: tuple[int, int, int, int]) -> ImageStep:
    """Crop to the pixel box (left, top, right, bottom)."""
    return ImageStep(CROP_OPERATION, box=tuple(int(value) for value in box))


def grey() -> ImageStep:
    """Conversion to grey levels (PIL ``convert('L')``, ITU-R 601 luminance)."""
    return ImageStep(GREY_OPERATION)


def resize(width: int, height: int, resampling: str) -> ImageStep:
    """Resizing to ``width x height`` with a filter of ``RESAMPLING_FILTERS``."""
    return ImageStep(RESIZE_OPERATION, width=width, height=height, resampling=resampling)


def figure_data_box(settings: ObspySpectrogramConfig) -> tuple[int, int, int, int]:
    """Pixel box of the data area of the figures, inside the axes frame (the crop of the axes and the title).

    The position of the axes depends only on the size and resolution of the figure, so it is measured
    once on a synthetic component.

    Args:
        settings: Image settings (figure size, resolution, spectrogram options).

    Returns:
        Box (left, top, right, bottom), right and bottom excluded.
    """
    samples = np.random.default_rng(BOX_PROBE_SEED).normal(size=int(BOX_PROBE_RATE_HZ * BOX_PROBE_SECONDS))
    rgba, axes = draw_spectrogram_figure(samples, BOX_PROBE_RATE_HZ, settings)
    rows, columns = data_area(axes, rgba.shape[0])
    return columns.start, rows.start, columns.stop, rows.stop


def file_name(record: object, component: str, suffix: str) -> str:
    """Name of the image of one component of one record, the same in every stage folder."""
    return f"{record}_{component}{suffix}"


def step_folder(stage_dir: Path, steps: Sequence[ImageStep]) -> Path:
    """Folder of the outputs of a chain of steps applied to the figures.

    Args:
        stage_dir: Folder of the stages.
        steps: Steps applied after the figures, in order (empty: the figures themselves).

    Returns:
        ``stage_dir/figures/<step 1>/<step 2>/...``.
    """
    return Path(stage_dir, FIGURES_FOLDER, *(step.folder_name for step in steps))


def save_image(image: Image.Image, path: Path) -> None:
    """Save an image losslessly, TIFF files with ``TIFF_COMPRESSION``.

    Args:
        image: Image to save.
        path: Output file; its suffix gives the format.
    """
    if path.suffix == TIFF_SUFFIX:
        image.save(path, compression=TIFF_COMPRESSION)
    else:
        image.save(path)


def step_suffix(position: int, png_from_step: int | None) -> str:
    """File format of the output of a step.

    Args:
        position: Position of the step, from 1 (0: the figures, always TIFF as in the script of Shalabi et al.).
        png_from_step: First step saved as PNG, or None for TIFF everywhere.

    Returns:
        ``.png`` or ``.tiff``.
    """
    return PNG_SUFFIX if png_from_step is not None and position >= png_from_step else TIFF_SUFFIX


def draw_record_figures(
    trace: np.ndarray,
    record: pd.Series,
    *,
    stored_rate_hz: float,
    preprocessing: PreprocessingConfig,
    tolerance: float,
    figures_dir: Path,
    components: Sequence[str],
    rate_column: str = ORIGINAL_SAMPLING_RATE_COLUMN,
) -> dict[str, float | bool]:
    """Draw and save as TIFF the whole ObsPy figure of each component of one record.

    Args:
        trace: Stored trace, shape (components, samples).
        record: Metadata row of the record (its name is the record index).
        stored_rate_hz: Sampling rate of the stored traces.
        preprocessing: Preprocessing configuration with the ``obspy_spectrogram`` settings.
        tolerance: Zero threshold used to find the zero padding.
        figures_dir: Folder of the figures.
        components: Name of each component, in storage order.
        rate_column: Column with the original sampling rate of the waveforms read.

    Returns:
        Row of the figures table: sampling rate of the figures and whether each component has a figure.
    """
    settings = preprocessing.obspy_spectrogram
    transformed = transformed_segments(trace, record, stored_rate_hz, preprocessing, tolerance, rate_column)
    row: dict[str, float | bool] = {SAMPLING_RATE_COLUMN: transformed.sampling_rate_hz}
    for component, samples in zip(components, transformed.segments):
        drawn = samples is not None and window_count(len(samples), settings) >= MIN_WINDOWS
        row[HAS_FIGURE_COLUMN_FORMAT.format(component)] = drawn
        if drawn:
            rgba, _ = draw_spectrogram_figure(samples, transformed.sampling_rate_hz, settings)
            save_image(Image.fromarray(rgba), figures_dir / file_name(record.name, component, TIFF_SUFFIX))
    return row


def read_figures_table(stage_dir: Path) -> pd.DataFrame:
    """Figures table of a stage folder (empty if no record has been drawn).

    Args:
        stage_dir: Folder of the stages.

    Returns:
        Table indexed by record.
    """
    path = Path(stage_dir, FIGURES_FOLDER, FIGURES_TABLE)
    return pd.read_csv(path, index_col=0) if path.is_file() else pd.DataFrame()


def store_figures(
    records: pd.DataFrame,
    batch_source: Callable[[pd.DataFrame], Iterable[tuple[pd.DataFrame, np.ndarray]]],
    stored_rate_hz: float,
    preprocessing: PreprocessingConfig,
    tolerance: float,
    stage_dir: Path,
    components: Sequence[str],
    rate_column: str = ORIGINAL_SAMPLING_RATE_COLUMN,
) -> pd.DataFrame:
    """Draw the figures of the records not drawn yet (stage 1, resumable).

    The figures are drawn in ``preprocessing.obspy_spectrogram.workers`` processes; the figures table is
    written after every batch, so an interrupted run resumes from the records not in it.

    Args:
        records: Metadata rows of the records.
        batch_source: Function returning (records, traces) batches for a subset of the records.
        stored_rate_hz: Sampling rate of the stored traces.
        preprocessing: Preprocessing configuration with the ``obspy_spectrogram`` settings.
        tolerance: Zero threshold used to find the zero padding.
        stage_dir: Folder of the stages.
        components: Name of each component, in storage order.
        rate_column: Column with the original sampling rate of the waveforms read.

    Returns:
        Figures table of all the records drawn in the folder.
    """
    figures_dir = step_folder(stage_dir, ())
    figures_dir.mkdir(parents=True, exist_ok=True)
    table = read_figures_table(stage_dir)
    missing = records[~records.index.isin(table.index)]
    draw = partial(draw_record_figures, stored_rate_hz=stored_rate_hz, preprocessing=preprocessing,
                   tolerance=tolerance, figures_dir=figures_dir, components=tuple(components),
                   rate_column=rate_column)
    with tqdm(total=len(records), initial=len(records) - len(missing), desc="figures") as progress, \
            image_mapper(preprocessing.obspy_spectrogram.workers) as map_records:
        for batch, traces in batch_source(missing):
            rows = list(map_records(draw, list(traces), [record for _, record in batch.iterrows()]))
            table = pd.concat([table, pd.DataFrame(rows, index=batch.index)])
            table.to_csv(figures_dir / FIGURES_TABLE)
            progress.update(len(batch))
    return table


def figure_names(figures: pd.DataFrame, components: Sequence[str]) -> list[tuple[object, str]]:
    """Records and components with a figure.

    Args:
        figures: Figures table of the records.
        components: Name of each component.

    Returns:
        List of (record, component) pairs.
    """
    return [(record, component) for record, row in figures.iterrows() for component in components
            if bool(row[HAS_FIGURE_COLUMN_FORMAT.format(component)])]


def apply_steps(
    stage_dir: Path,
    steps: Sequence[ImageStep],
    figures: pd.DataFrame,
    components: Sequence[str],
    png_from_step: int | None,
) -> tuple[Path, str]:
    """Apply a chain of image steps to the saved figures, saving the output of every step (stage 2).

    Outputs already saved by an earlier run, or by another chain with the same first steps, are reused.

    Args:
        stage_dir: Folder of the stages.
        steps: Steps in order.
        figures: Figures table of the records to process.
        components: Name of each component.
        png_from_step: First step (from 1) whose output is saved as PNG; the earlier ones are saved as TIFF.
            None keeps TIFF everywhere.

    Returns:
        Tuple (folder of the outputs of the last step, their file suffix).

    Raises:
        ValueError: If ``png_from_step`` is outside 1 to the number of steps.
    """
    if png_from_step is not None and not 1 <= png_from_step <= len(steps):
        raise ValueError(f"png_from_step must be between 1 and {len(steps)}, or None; got {png_from_step}.")
    pairs = figure_names(figures, components)
    for position, step in enumerate(steps, start=1):
        source = step_folder(stage_dir, steps[:position - 1])
        target = step_folder(stage_dir, steps[:position])
        source_suffix, target_suffix = step_suffix(position - 1, png_from_step), step_suffix(position, png_from_step)
        target.mkdir(parents=True, exist_ok=True)
        for record, component in tqdm(pairs, desc=f"{position}. {step.folder_name}"):
            output = target / file_name(record, component, target_suffix)
            if not output.exists():
                with Image.open(source / file_name(record, component, source_suffix)) as image:
                    save_image(step.apply(image), output)
    return step_folder(stage_dir, steps), step_suffix(len(steps), png_from_step)


def read_stage_images(folder: Path, suffix: str, figures: pd.DataFrame, components: Sequence[str],
                      empty_value: float) -> np.ndarray:
    """Grey-level images of the records from the outputs of a chain of steps, divided by 255 (stage 3).

    Args:
        folder: Output folder of the last step (grey-level images).
        suffix: File suffix of the images.
        figures: Figures table of the records, in the order of the rows returned.
        components: Name of each component.
        empty_value: Value of a component without figure.

    Returns:
        Array of shape (records, components, height, width), float32 in [0, 1], row 0 at the lowest frequency.

    Raises:
        ValueError: If an image is not in grey levels or the images differ in size.
    """
    planes: list[list[np.ndarray | None]] = []
    shapes: set[tuple[int, int]] = set()
    for record, row in figures.iterrows():
        record_planes: list[np.ndarray | None] = []
        for component in components:
            if not bool(row[HAS_FIGURE_COLUMN_FORMAT.format(component)]):
                record_planes.append(None)
                continue
            path = folder / file_name(record, component, suffix)
            with Image.open(path) as image:
                if image.mode != GREY_MODE:
                    raise ValueError(f"{path} is not in grey levels (mode {image.mode}).")
                plane = np.asarray(image, dtype=np.float32)[::-1, :] / GREY_LEVELS
            shapes.add(plane.shape)
            record_planes.append(plane)
        planes.append(record_planes)
    if len(shapes) != 1:
        raise ValueError(f"The images in {folder} must have one size; found {sorted(shapes)}.")
    shape = shapes.pop()
    empty = np.full(shape, empty_value, dtype=np.float32)
    return np.stack([np.stack([empty if plane is None else plane for plane in record_planes])
                     for record_planes in planes])
