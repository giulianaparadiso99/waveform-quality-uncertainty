"""Export of the stored ObsPy-style images as PNG files read by the code of Shalabi et al. (2026).

The published code of Shalabi et al. reads one 8-bit grey-level PNG per component, named
``<class prefix>_<channel code>_<index>.png`` in one folder per class (``GoodQuality/GQ_HNE_12.png``,
``BadQuality/BQ_HNZ_7.png``), and stacks the three components of each index into one input. Exporting
the images of notebook 02d in this layout lets their training code run on our data unchanged.

The stored grey levels (values in [0, 1]) are written as 8-bit integers (round(255 x value)), the
quantization of the PNG figures of Shalabi et al., with the highest frequency in the top row as in a
spectrogram figure. A table maps every exported index to the record it comes from.

``export_stage_pngs`` exports instead the grey-level PNG files of the last step of a chain of image
steps (``wqu.preprocessing.staged_figures``): the files are copied unchanged, so that the training code
of Shalabi et al. reads exactly the images produced by the chain.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import shutil

import h5py
import numpy as np
import pandas as pd
from PIL import Image

from wqu.config import OBSPY_REPRESENTATION
from wqu.preprocessing.pipeline import FEATURE_INDEX_COLUMN
from wqu.preprocessing.staged_figures import GREY_MODE, HAS_FIGURE_COLUMN_FORMAT, PNG_SUFFIX, file_name

GREY_LEVELS = 255
FILE_NAME_FORMAT = "{prefix}_{channel}_{index}.png"
EXPORT_TABLE_FILE = "exported_records.csv"
EXPORT_INDEX_COLUMN = "export_index"


@dataclass(frozen=True)
class ClassFolder:
    """Folder and file prefix of the PNG images of one class.

    Attributes:
        folder: Name of the folder of the class (e.g. ``GoodQuality``).
        prefix: Prefix of the file names (e.g. ``GQ``).
    """

    folder: str
    prefix: str


def grey_levels_to_uint8(image: np.ndarray) -> np.ndarray:
    """Convert grey levels in [0, 1] to 8-bit integers.

    Args:
        image: Array of grey levels in [0, 1].

    Returns:
        Array of the same shape with dtype uint8 (round(255 x value)).

    Raises:
        ValueError: If a value is outside [0, 1] or not finite.
    """
    values = np.asarray(image, dtype=np.float64)
    if not np.isfinite(values).all() or values.min() < 0.0 or values.max() > 1.0:
        raise ValueError("Grey levels must be finite and within [0, 1].")
    return np.rint(values * GREY_LEVELS).astype(np.uint8)


def figure_orientation(component_image: np.ndarray) -> np.ndarray:
    """Component image with the highest frequency in the top row, as in a spectrogram figure.

    Args:
        component_image: Image of shape (frequencies, times), lowest frequency in row 0.

    Returns:
        Image flipped along the frequency axis.
    """
    return component_image[::-1, :]


def png_path(output_dir: Path, class_folder: ClassFolder, channel: str, index: int) -> Path:
    """Path of the PNG of one component of one exported record.

    Args:
        output_dir: Folder holding one subfolder per class.
        class_folder: Folder and prefix of the class.
        channel: Channel code of the component (e.g. ``HNE``).
        index: Index of the exported record.

    Returns:
        ``output_dir/<folder>/<prefix>_<channel>_<index>.png``.
    """
    return output_dir / class_folder.folder / FILE_NAME_FORMAT.format(prefix=class_folder.prefix, channel=channel,
                                                                      index=index)


def write_record_pngs(image: np.ndarray, output_dir: Path, class_folder: ClassFolder, channels: Sequence[str],
                      index: int) -> None:
    """Write the PNG of every component of one record.

    Args:
        image: Stored image of shape (components, frequencies, times), grey levels in [0, 1].
        output_dir: Folder holding one subfolder per class.
        class_folder: Folder and prefix of the class of the record.
        channels: Channel code of each component, in the order of the stored components.
        index: Index of the exported record.

    Raises:
        ValueError: If the number of channel codes differs from the number of components.
    """
    if len(channels) != image.shape[0]:
        raise ValueError(f"{len(channels)} channel codes for {image.shape[0]} components.")
    for component_image, channel in zip(image, channels):
        pixels = grey_levels_to_uint8(figure_orientation(component_image))
        Image.fromarray(pixels).save(png_path(output_dir, class_folder, channel, index))


def export_png_images(
    features_path: Path,
    records: pd.DataFrame,
    label_column: str,
    class_folders: Mapping[int, ClassFolder],
    channels: Sequence[str],
    output_dir: Path,
    batch_size: int,
) -> pd.DataFrame:
    """Write the images of the records as PNG files in the layout of Shalabi et al.

    The export index of a record is its feature index, unique across the classes.

    Args:
        features_path: Feature file of notebook 02d.
        records: Records to export, with the feature index and the label.
        label_column: Label column.
        class_folders: Folder and prefix of each label.
        channels: Channel code of each stored component, in storage order.
        output_dir: Folder that receives one subfolder per class and the table of the exported records.
        batch_size: Records read from the feature file at a time.

    Returns:
        Table of the exported records (original index, export index, label, class folder), also written
        to ``output_dir/exported_records.csv``.

    Raises:
        KeyError: If a label has no class folder.
    """
    missing = sorted(set(records[label_column].unique()) - set(class_folders))
    if missing:
        raise KeyError(f"No class folder for the labels {missing}.")
    for class_folder in class_folders.values():
        (output_dir / class_folder.folder).mkdir(parents=True, exist_ok=True)
    ordered = records.sort_values(FEATURE_INDEX_COLUMN)
    feature_rows = ordered[FEATURE_INDEX_COLUMN].to_numpy()
    labels = ordered[label_column].to_numpy()
    with h5py.File(features_path, mode="r") as stored:
        images = stored[OBSPY_REPRESENTATION]
        for start in range(0, len(ordered), batch_size):
            rows = feature_rows[start:start + batch_size]
            batch = images[rows[0]:rows[-1] + 1]
            for row, label in zip(rows, labels[start:start + batch_size]):
                write_record_pngs(batch[row - rows[0]], output_dir, class_folders[int(label)], channels, int(row))
    table = pd.DataFrame({
        EXPORT_INDEX_COLUMN: feature_rows,
        label_column: labels,
        "class_folder": [class_folders[int(label)].folder for label in labels],
    }, index=ordered.index)
    table.to_csv(output_dir / EXPORT_TABLE_FILE)
    return table


def stage_image_size(folder: Path, suffix: str) -> tuple[int, int]:
    """Size of the images of a stage folder, read from its first image.

    Args:
        folder: Output folder of a step.
        suffix: File suffix of the images.

    Returns:
        (width, height) in pixels.

    Raises:
        FileNotFoundError: If the folder has no image with this suffix.
    """
    first = next(iter(sorted(folder.glob(f"*{suffix}"))), None)
    if first is None:
        raise FileNotFoundError(f"No {suffix} image in {folder}.")
    with Image.open(first) as image:
        return image.size


def uniform_grey_png(path: Path, size: tuple[int, int], value: float) -> None:
    """Write a grey-level PNG of uniform value (the image of a component without figure).

    Args:
        path: Output file.
        size: (width, height) in pixels.
        value: Grey level in [0, 1].
    """
    pixels = np.full((size[1], size[0]), grey_levels_to_uint8(np.array([value]))[0], dtype=np.uint8)
    Image.fromarray(pixels, mode=GREY_MODE).save(path)


def export_stage_pngs(
    folder: Path,
    suffix: str,
    figures: pd.DataFrame,
    labels: pd.Series,
    class_folders: Mapping[int, ClassFolder],
    components: Sequence[str],
    channels: Sequence[str],
    output_dir: Path,
    empty_value: float,
) -> pd.DataFrame:
    """Copy the grey-level images of a stage folder in the layout of Shalabi et al.

    The export index of a record is its index in the metadata. The image of a component with a
    figure is copied unchanged (highest frequency in the top row, as drawn); a component without
    figure gets an image of uniform grey ``empty_value``, as in the feature files, so that the
    record keeps its three components (the code of Shalabi et al. drops incomplete records).

    Args:
        folder: Output folder of the last step of a chain (grey-level images).
        suffix: File suffix of the images (``.png``).
        figures: Figures table of the records (``has_figure_<component>`` columns), indexed by record.
        labels: Label of each record of ``figures``.
        class_folders: Folder and prefix of each label.
        components: Name of each component, in the order of ``channels``.
        channels: Channel code written for each component.
        output_dir: Folder that receives one subfolder per class and the table ``exported_records.csv``.
        empty_value: Grey level of a component without figure.

    Returns:
        Table indexed by record with the export index, the label, the class folder and the number of
        components without figure.

    Raises:
        ValueError: If the numbers of components and channel codes differ, a label has no class folder,
            the images are not PNG files or some record has no label.
    """
    if len(components) != len(channels):
        raise ValueError(f"{len(channels)} channel codes for {len(components)} components.")
    if suffix != PNG_SUFFIX:
        raise ValueError(f"The code of Shalabi et al. reads PNG files; the images of {folder} are {suffix}.")
    missing_labels = figures.index.difference(labels.index)
    if len(missing_labels):
        raise ValueError(f"{len(missing_labels)} records without label, e.g. {list(missing_labels[:5])}.")
    unknown = set(labels.loc[figures.index].astype(int)) - set(class_folders)
    if unknown:
        raise ValueError(f"No class folder for the labels {sorted(unknown)}.")
    for class_folder in class_folders.values():
        (output_dir / class_folder.folder).mkdir(parents=True, exist_ok=True)
    size = stage_image_size(folder, suffix)
    rows = []
    for record, row in figures.iterrows():
        label = int(labels.loc[record])
        class_folder = class_folders[label]
        n_empty = 0
        for component, channel in zip(components, channels):
            target = png_path(output_dir, class_folder, channel, int(record))
            if bool(row[HAS_FIGURE_COLUMN_FORMAT.format(component)]):
                source = folder / file_name(record, component, suffix)
                shutil.copyfile(source, target)
            else:
                uniform_grey_png(target, size, empty_value)
                n_empty += 1
        rows.append({EXPORT_INDEX_COLUMN: int(record), labels.name or "label": label,
                     "class_folder": class_folder.folder, "components_without_figure": n_empty})
    table = pd.DataFrame(rows, index=figures.index)
    table.to_csv(output_dir / EXPORT_TABLE_FILE)
    return table
