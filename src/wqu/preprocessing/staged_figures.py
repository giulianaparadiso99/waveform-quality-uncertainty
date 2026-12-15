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

When disk space is short, the stages need not be kept: ``store_chain_outputs`` draws the figures in memory,
applies a whole chain of steps and saves only the outputs of its last step (with a table of the records in
that folder), and ``apply_steps`` with ``save_intermediate=False`` applies a chain to saved figures saving
only its last step. The outputs are the same files, in the same folder, as with every stage saved.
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
# Table of the records of a chain computed without saving the stages, in the folder of its last step.
CHAIN_TABLE = "records.csv"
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



def lanczos_chain(settings: ObspySpectrogramConfig, lanczos_size: int = 540, image_size: int = 64
                  ) -> tuple[ImageStep, ...]:
    """Chain of steps of the preprocessing of Shalabi et al. as reconstructed from their thesis.

    Crop of the data area of the ObsPy figure, LANCZOS resizing to ``lanczos_size`` (their saved PNG), grey levels
    and bilinear resizing to ``image_size`` (the input of their networks).

    Args:
        settings: Figure settings (the crop box depends on the size and resolution of the figure).
        lanczos_size: Side of the LANCZOS resizing, pixels.
        image_size: Side of the network input, pixels.

    Returns:
        The four steps, in order.
    """
    return (crop(figure_data_box(settings)), resize(lanczos_size, lanczos_size, "lanczos"), grey(),
            resize(image_size, image_size, "bilinear"))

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


def record_figures(
    trace: np.ndarray,
    record: pd.Series,
    *,
    stored_rate_hz: float,
    preprocessing: PreprocessingConfig,
    tolerance: float,
    components: Sequence[str],
    rate_column: str = ORIGINAL_SAMPLING_RATE_COLUMN,
) -> tuple[dict[str, float | bool], dict[str, np.ndarray]]:
    """Draw the whole ObsPy figure of each component of one record, in memory.

    Args:
        trace: Stored trace, shape (components, samples).
        record: Metadata row of the record (its name is the record index).
        stored_rate_hz: Sampling rate of the stored traces.
        preprocessing: Preprocessing configuration with the ``obspy_spectrogram`` settings.
        tolerance: Zero threshold used to find the zero padding.
        components: Name of each component, in storage order.
        rate_column: Column with the original sampling rate of the waveforms read.

    Returns:
        Tuple (row of the figures table: sampling rate and whether each component has a figure;
        RGBA pixels of the figure of each component with a figure).
    """
    settings = preprocessing.obspy_spectrogram
    transformed = transformed_segments(trace, record, stored_rate_hz, preprocessing, tolerance, rate_column)
    row: dict[str, float | bool] = {SAMPLING_RATE_COLUMN: transformed.sampling_rate_hz}
    pixels: dict[str, np.ndarray] = {}
    for component, samples in zip(components, transformed.segments):
        drawn = samples is not None and window_count(len(samples), settings) >= MIN_WINDOWS
        row[HAS_FIGURE_COLUMN_FORMAT.format(component)] = drawn
        if drawn:
            pixels[component], _ = draw_spectrogram_figure(samples, transformed.sampling_rate_hz, settings)
    return row, pixels


def apply_chain(image: Image.Image, steps: Sequence[ImageStep]) -> Image.Image:
    """Apply a chain of image steps in memory.

    Args:
        image: PIL image.
        steps: Steps in order.

    Returns:
        Output of the last step.
    """
    for step in steps:
        image = step.apply(image)
    return image


def draw_record_figures(
    trace: np.ndarray,
    record: pd.Series,
    *,
    figures_dir: Path,
    **drawing: object,
) -> dict[str, float | bool]:
    """Draw and save as TIFF the whole ObsPy figure of each component of one record.

    Args:
        trace: Stored trace, shape (components, samples).
        record: Metadata row of the record (its name is the record index).
        figures_dir: Folder of the figures.
        **drawing: Keyword arguments of ``record_figures`` (sampling rate, configuration, tolerance,
            components, rate column).

    Returns:
        Row of the figures table: sampling rate of the figures and whether each component has a figure.
    """
    row, pixels = record_figures(trace, record, **drawing)
    for component, rgba in pixels.items():
        save_image(Image.fromarray(rgba), figures_dir / file_name(record.name, component, TIFF_SUFFIX))
    return row


def draw_record_chain(
    trace: np.ndarray,
    record: pd.Series,
    *,
    steps: tuple[ImageStep, ...],
    output_dir: Path,
    suffix: str,
    **drawing: object,
) -> dict[str, float | bool]:
    """Draw the figures of one record in memory, apply a chain of steps and save only its last output.

    Args:
        trace: Stored trace, shape (components, samples).
        record: Metadata row of the record (its name is the record index).
        steps: Steps in order.
        output_dir: Folder of the outputs of the last step.
        suffix: File suffix of the outputs.
        **drawing: Keyword arguments of ``record_figures``.

    Returns:
        Row of the figures table of the record.
    """
    row, pixels = record_figures(trace, record, **drawing)
    for component, rgba in pixels.items():
        save_image(apply_chain(Image.fromarray(rgba), steps), output_dir / file_name(record.name, component, suffix))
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


def store_records(
    records: pd.DataFrame,
    batch_source: Callable[[pd.DataFrame], Iterable[tuple[pd.DataFrame, np.ndarray]]],
    worker: Callable[..., dict[str, float | bool]],
    table_path: Path,
    workers: int,
    description: str,
) -> pd.DataFrame:
    """Run a drawing function on the records not in a table yet, in parallel, writing the table after every batch.

    The batch source may yield the traces of the records or any other per-record input of the worker (for
    example the paths of downloaded files).

    Args:
        records: Metadata rows of the records.
        batch_source: Function returning (records, inputs) batches for a subset of the records.
        worker: Function of (input, record) returning the row of the record (saving its images).
        table_path: Table of the records done (read to resume, written after every batch).
        workers: Processes.
        description: Label of the progress bar.

    Returns:
        Table of all the records done.
    """
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(table_path, index_col=0) if table_path.is_file() else pd.DataFrame()
    missing = records[~records.index.isin(table.index)]
    with tqdm(total=len(records), initial=len(records) - len(missing), desc=description) as progress, \
            image_mapper(workers) as map_records:
        for batch, traces in batch_source(missing):
            rows = list(map_records(worker, list(traces), [record for _, record in batch.iterrows()]))
            table = pd.concat([table, pd.DataFrame(rows, index=batch.index)])
            table.to_csv(table_path)
            progress.update(len(batch))
    return table


def _drawing_arguments(stored_rate_hz: float, preprocessing: PreprocessingConfig, tolerance: float,
                       components: Sequence[str], rate_column: str) -> dict[str, object]:
    """Keyword arguments of ``record_figures``."""
    return {"stored_rate_hz": stored_rate_hz, "preprocessing": preprocessing, "tolerance": tolerance,
            "components": tuple(components), "rate_column": rate_column}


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
    """Draw and save the figures of the records not drawn yet (stage 1, resumable).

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
    worker = partial(draw_record_figures, figures_dir=figures_dir,
                     **_drawing_arguments(stored_rate_hz, preprocessing, tolerance, components, rate_column))
    return store_records(records, batch_source, worker, figures_dir / FIGURES_TABLE,
                          preprocessing.obspy_spectrogram.workers, "figures")


def store_chain_outputs(
    records: pd.DataFrame,
    batch_source: Callable[[pd.DataFrame], Iterable[tuple[pd.DataFrame, np.ndarray]]],
    stored_rate_hz: float,
    preprocessing: PreprocessingConfig,
    tolerance: float,
    stage_dir: Path,
    components: Sequence[str],
    steps: Sequence[ImageStep],
    png_from_step: int | None,
    rate_column: str = ORIGINAL_SAMPLING_RATE_COLUMN,
) -> tuple[Path, str, pd.DataFrame]:
    """Draw the figures in memory, apply a chain of steps and save only the outputs of its last step (resumable).

    Neither the figures nor the intermediate steps are saved. The outputs go to the folder of the last
    step, the same as with ``store_figures`` and ``apply_steps``, with the table ``records.csv`` of the
    records done (the figures table of these records); an interrupted run resumes from the records not in it.

    Args:
        records: Metadata rows of the records.
        batch_source: Function returning (records, traces) batches for a subset of the records.
        stored_rate_hz: Sampling rate of the stored traces.
        preprocessing: Preprocessing configuration with the ``obspy_spectrogram`` settings.
        tolerance: Zero threshold used to find the zero padding.
        stage_dir: Folder of the stages.
        components: Name of each component, in storage order.
        steps: Steps in order (at least one).
        png_from_step: First step (from 1) saved as PNG, as in ``apply_steps``; only the format of the last
            step matters here.
        rate_column: Column with the original sampling rate of the waveforms read.

    Returns:
        Tuple (folder of the outputs, their file suffix, table of the records done).

    Raises:
        ValueError: If there are no steps or ``png_from_step`` is outside 1 to the number of steps.
    """
    _check_chain(steps, png_from_step)
    output_dir = step_folder(stage_dir, steps)
    suffix = step_suffix(len(steps), png_from_step)
    worker = partial(draw_record_chain, steps=tuple(steps), output_dir=output_dir, suffix=suffix,
                     **_drawing_arguments(stored_rate_hz, preprocessing, tolerance, components, rate_column))
    table = store_records(records, batch_source, worker, output_dir / CHAIN_TABLE,
                           preprocessing.obspy_spectrogram.workers, f"figures and {len(steps)} steps")
    return output_dir, suffix, table


def read_chain_table(stage_dir: Path, steps: Sequence[ImageStep]) -> pd.DataFrame:
    """Table of the records of a chain computed by ``store_chain_outputs`` (empty if none).

    Args:
        stage_dir: Folder of the stages.
        steps: Steps of the chain.

    Returns:
        Table indexed by record.
    """
    path = step_folder(stage_dir, steps) / CHAIN_TABLE
    return pd.read_csv(path, index_col=0) if path.is_file() else pd.DataFrame()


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


def _check_chain(steps: Sequence[ImageStep], png_from_step: int | None) -> None:
    """Check that a chain has steps and a valid first PNG step.

    Raises:
        ValueError: If there are no steps or ``png_from_step`` is outside 1 to the number of steps.
    """
    if not steps:
        raise ValueError("A chain needs at least one step.")
    if png_from_step is not None and not 1 <= png_from_step <= len(steps):
        raise ValueError(f"png_from_step must be between 1 and {len(steps)}, or None; got {png_from_step}.")


def apply_steps(
    stage_dir: Path,
    steps: Sequence[ImageStep],
    figures: pd.DataFrame,
    components: Sequence[str],
    png_from_step: int | None,
    save_intermediate: bool = True,
) -> tuple[Path, str]:
    """Apply a chain of image steps to the saved figures (stage 2).

    With ``save_intermediate`` the output of every step is saved, and outputs already saved by an earlier
    run, or by another chain with the same first steps, are reused. Without it the whole chain is applied in
    memory to each figure and only the outputs of the last step are saved (those already saved are reused).

    Args:
        stage_dir: Folder of the stages.
        steps: Steps in order.
        figures: Figures table of the records to process.
        components: Name of each component.
        png_from_step: First step (from 1) whose output is saved as PNG; the earlier ones are saved as TIFF.
            None keeps TIFF everywhere.
        save_intermediate: Whether to save the outputs of the steps before the last one.

    Returns:
        Tuple (folder of the outputs of the last step, their file suffix).

    Raises:
        ValueError: If there are no steps or ``png_from_step`` is outside 1 to the number of steps.
    """
    _check_chain(steps, png_from_step)
    pairs = figure_names(figures, components)
    chains = (tuple((position, steps[position - 1:position]) for position in range(1, len(steps) + 1))
              if save_intermediate else ((len(steps), tuple(steps)),))
    for position, chain in chains:
        source = step_folder(stage_dir, steps[:position - len(chain)])
        source_suffix = step_suffix(position - len(chain), png_from_step)
        target = step_folder(stage_dir, steps[:position])
        target_suffix = step_suffix(position, png_from_step)
        target.mkdir(parents=True, exist_ok=True)
        label = steps[position - 1].folder_name if save_intermediate else f"{len(steps)} steps, last saved"
        for record, component in tqdm(pairs, desc=f"{position}. {label}"):
            output = target / file_name(record, component, target_suffix)
            if not output.exists():
                with Image.open(source / file_name(record, component, source_suffix)) as image:
                    save_image(apply_chain(image, chain), output)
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
