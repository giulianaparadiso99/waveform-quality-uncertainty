"""From stored traces to spectrogram and scalogram arrays.

``process_record`` chains the windowing and the transforms for one record;
``window_table`` and ``preprocess_and_store`` apply them to batches of records,
so the same code runs on the development subset and on the full dataset.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from wqu.config import (
    CLAMPED_WINDOW_PLACEMENT,
    DEFAULT_WINDOW_PLACEMENT,
    FULL_WINDOW_PLACEMENT,
    VALID_REPRESENTATIONS,
    PreprocessingConfig,
)
from wqu.data.loading import CV_COMPONENTS, read_metadata_csv
from wqu.preprocessing.anchoring import window_anchor
from wqu.preprocessing.transform import (
    TimeFrequencyGrid,
    build_grid,
    grid_from_axes,
    power_to_db,
    scalogram,
    spectrogram,
)
from wqu.preprocessing.windowing import (
    WindowBounds,
    clamp_window_bounds,
    extract_segment,
    full_trace_bounds,
    prepare_trace,
    recorded_span,
    resample_segment,
    taper_segment,
    window_bounds,
    window_cut_statistics,
)

REPRESENTATIONS: tuple[str, ...] = ("spectrogram", "scalogram")
FEATURE_INDEX_COLUMN = "feature_index"
FEATURE_DTYPE = "float16"
RECORD_KEYS_DATASET = "record_keys"
PROCESSED_DATASET = "processed"
STATISTICS_GROUP = "record_statistics"
WINDOW_PLACEMENT_ATTRIBUTE = "window_placement"
ANCHOR_OFFSET_COLUMN = "anchor_offset_s"
PARTIAL_SUFFIX = ".partial.h5"
# Records read at a time when a feature file is scanned for rows never written.
SCAN_BLOCK_RECORDS = 4096


@dataclass(frozen=True)
class ProcessedRecord:
    """Result of the preprocessing of one record.

    Attributes:
        bounds: Analysis window in samples of the stored trace.
        statistics: Window statistics (see ``window_cut_statistics``).
        window_waveform: Resampled waveform of the analysis window, shape (components, samples).
        power: Power per representation, each of shape (components, frequencies, times).
    """

    bounds: WindowBounds
    statistics: dict[str, float]
    window_waveform: np.ndarray
    power: dict[str, np.ndarray]


def grid_from_config(config: PreprocessingConfig) -> TimeFrequencyGrid:
    """Build the common time-frequency grid from the configuration.

    Args:
        config: Preprocessing configuration.

    Returns:
        TimeFrequencyGrid.
    """
    return build_grid(
        config.min_frequency_hz, config.max_frequency_hz, config.n_frequencies, config.window_length_s, config.n_times
    )


def locate_window(
    trace: np.ndarray, record: pd.Series, sampling_rate_hz: float, config: PreprocessingConfig, tolerance: float
) -> tuple[np.ndarray, WindowBounds, dict[str, float]]:
    """Remove the mean of the recorded samples and locate the analysis window around its anchor.

    With ``config.window_placement == "clamped"`` the window is shifted inside the span recorded
    by all components, keeping half an STFT window of data beyond each end when possible
    (``clamp_window_bounds``); with ``"full"`` the window is the whole stored trace.

    Args:
        trace: Stored trace, shape (components, samples).
        record: Metadata row of the record (used by the metadata-based anchoring methods).
        sampling_rate_hz: Sampling rate of the stored trace.
        config: Preprocessing configuration.
        tolerance: Zero threshold used to find the zero padding.

    Returns:
        Tuple (mean-removed trace, window bounds, window statistics); the statistics include
        ``window_shift_s``, the shift from the window placed around the anchor.

    Raises:
        ValueError: With the ``full`` placement, if the trace length differs from ``config.trace_length_s``.
    """
    prepared = prepare_trace(trace, tolerance)
    anchor = window_anchor(prepared, record, sampling_rate_hz, config.anchor_method, config.anchoring)
    anchored = window_bounds(
        anchor, sampling_rate_hz, config.pre_anchor_s, config.post_anchor_s, config.context_margin_s
    )
    bounds = anchored
    if config.window_placement == FULL_WINDOW_PLACEMENT:
        n_samples = prepared.centred.shape[-1]
        if n_samples != int(round(config.trace_length_s * sampling_rate_hz)):
            raise ValueError(
                f"Trace of {n_samples / sampling_rate_hz:g} s, but the full window is {config.trace_length_s:g} s "
                "(data.waveform_length_s)."
            )
        bounds = full_trace_bounds(anchor, n_samples, sampling_rate_hz, config.context_margin_s)
    elif config.window_placement == CLAMPED_WINDOW_PLACEMENT:
        edge_samples = int(round(config.stft_window_s / 2.0 * sampling_rate_hz))
        bounds = clamp_window_bounds(anchored, *recorded_span(prepared), edge_samples)
    statistics = window_cut_statistics(prepared.centred, bounds, tolerance, sampling_rate_hz)
    statistics["window_shift_s"] = (bounds.window_start - anchored.window_start) / sampling_rate_hz
    return prepared.centred, bounds, statistics


def process_record(
    trace: np.ndarray,
    record: pd.Series,
    sampling_rate_hz: float,
    config: PreprocessingConfig,
    grid: TimeFrequencyGrid,
    tolerance: float,
) -> ProcessedRecord:
    """Window, condition and transform one record.

    Args:
        trace: Stored trace, shape (components, samples).
        record: Metadata row of the record.
        sampling_rate_hz: Sampling rate of the stored trace.
        config: Preprocessing configuration.
        grid: Common time-frequency grid.
        tolerance: Zero threshold used to find the zero padding.

    Returns:
        ProcessedRecord with power arrays (not yet in decibels).
    """
    centred, bounds, statistics = locate_window(trace, record, sampling_rate_hz, config, tolerance)
    segment = taper_segment(extract_segment(centred, bounds.segment_start, bounds.segment_stop), config.taper_fraction)
    resampled = resample_segment(
        segment, sampling_rate_hz, config.target_sampling_rate_hz, config.antialias_corner_hz, config.antialias_order
    )
    rate = config.target_sampling_rate_hz
    margin_samples = int(round(config.context_margin_s * rate))
    window_samples = int(round(config.window_length_s * rate))
    power = {
        "spectrogram": spectrogram(
            resampled, rate, grid, config.context_margin_s, config.stft_window_s, config.stft_window_type
        ),
        "scalogram": scalogram(resampled, rate, grid, config.context_margin_s, config.window_length_s, config.morlet_w0),
    }
    return ProcessedRecord(
        bounds=bounds,
        statistics=statistics,
        window_waveform=resampled[:, margin_samples : margin_samples + window_samples],
        power=power,
    )


def window_table(
    batches: Iterable[tuple[pd.DataFrame, np.ndarray]],
    sampling_rate_hz: float,
    config: PreprocessingConfig,
    tolerance: float,
) -> pd.DataFrame:
    """Window statistics of every record, without computing the transforms.

    Args:
        batches: Iterable of (records, traces).
        sampling_rate_hz: Sampling rate of the stored traces.
        config: Preprocessing configuration.
        tolerance: Zero threshold.

    Returns:
        Table indexed like the records, with window bounds (samples) and statistics.
    """
    rows = {}
    for records, traces in batches:
        for (index, record), trace in zip(records.iterrows(), traces):
            _, bounds, statistics = locate_window(trace, record, sampling_rate_hz, config, tolerance)
            rows[index] = {**asdict(bounds), **statistics}
    return pd.DataFrame.from_dict(rows, orient="index")


def pooled_power_values(
    batches: Iterable[tuple[pd.DataFrame, np.ndarray]],
    sampling_rate_hz: float,
    config: PreprocessingConfig,
    tolerance: float,
) -> dict[str, np.ndarray]:
    """Pool all power values of the given records, per representation.

    Used to inspect the distributions before choosing the decibel floor.

    Args:
        batches: Iterable of (records, traces).
        sampling_rate_hz: Sampling rate of the stored traces.
        config: Preprocessing configuration.
        tolerance: Zero threshold.

    Returns:
        Mapping from representation to a flat array of power values.
    """
    grid = grid_from_config(config)
    pooled: dict[str, list[np.ndarray]] = {name: [] for name in REPRESENTATIONS}
    for records, traces in batches:
        for (_, record), trace in zip(records.iterrows(), traces):
            processed = process_record(trace, record, sampling_rate_hz, config, grid, tolerance)
            for name in REPRESENTATIONS:
                pooled[name].append(processed.power[name].ravel())
    return {name: np.concatenate(values) for name, values in pooled.items()}


def feature_file_path(config: PreprocessingConfig, source: str) -> Path:
    """Path of the feature file produced from a waveform source.

    The default placement keeps the original location; every other placement has its own
    subfolder, so the files of different placements (and their record tables) coexist.

    Args:
        config: Preprocessing configuration.
        source: Waveform source name (e.g. ``dev_subset``).

    Returns:
        ``output_dir/<source>/features.h5`` or ``output_dir/<source>/<placement>/features.h5``.
    """
    folder = config.output_dir / source
    if config.window_placement != DEFAULT_WINDOW_PLACEMENT:
        folder = folder / config.window_placement
    return folder / "features.h5"


def feature_window_placement(features_path: Path) -> str:
    """Window placement stored in a feature file (files written before the option: the default).

    Args:
        features_path: Feature file written by ``preprocess_and_store``.

    Returns:
        Placement name.
    """
    with h5py.File(features_path, mode="r") as stored:
        return str(stored.attrs.get(WINDOW_PLACEMENT_ATTRIBUTE, DEFAULT_WINDOW_PLACEMENT))


def check_feature_placement(features_path: Path, config: PreprocessingConfig) -> None:
    """Check that a feature file was written with the configured window placement.

    Args:
        features_path: Feature file written by ``preprocess_and_store``.
        config: Preprocessing configuration.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the stored placement differs from ``config.window_placement``.
    """
    if not features_path.is_file():
        raise FileNotFoundError(
            f"{features_path} does not exist: run the preprocessing with window placement '{config.window_placement}'."
        )
    stored = feature_window_placement(features_path)
    if stored != config.window_placement:
        raise ValueError(
            f"{features_path} was written with window placement '{stored}', "
            f"but the configuration uses '{config.window_placement}'."
        )


def anchor_offsets(records: pd.DataFrame, config: PreprocessingConfig) -> np.ndarray:
    """Seconds from the window start to the anchor of each record.

    Record tables written before the placement option have no ``anchor_offset_s`` column; their
    windows are anchored, so the offset is ``pre_anchor_s`` for every record.

    Args:
        records: Record table of a feature file (``read_feature_records``).
        config: Preprocessing configuration of the file.

    Returns:
        Array of offsets aligned with ``records``.

    Raises:
        ValueError: If the column is missing and the placement is not the default one.
    """
    if ANCHOR_OFFSET_COLUMN in records:
        return records[ANCHOR_OFFSET_COLUMN].to_numpy(dtype=float)
    if config.window_placement != DEFAULT_WINDOW_PLACEMENT:
        raise ValueError(f"The record table has no '{ANCHOR_OFFSET_COLUMN}' column; rerun the preprocessing.")
    return np.full(len(records), config.pre_anchor_s)


def _record_keys(records: pd.DataFrame) -> np.ndarray:
    """Identifiers of the records (metadata index as text), used to check a resumed file."""
    return records.index.astype(str).to_numpy(dtype=object)


def _open_feature_file(
    path: Path, records: pd.DataFrame, grid: TimeFrequencyGrid, config: PreprocessingConfig
) -> h5py.File:
    """Open an unfinished feature file to resume it, or create it.

    Args:
        path: Temporary HDF5 file.
        records: Records to process, in storage order.
        grid: Common time-frequency grid.
        config: Preprocessing configuration (stored as attributes of a new file).

    Returns:
        File open for writing.

    Raises:
        ValueError: If an existing unfinished file was created for different records or a different grid.
    """
    keys = _record_keys(records)
    shape = (len(records), len(CV_COMPONENTS), len(grid.frequencies_hz), len(grid.times_s))
    if path.exists():
        output = h5py.File(path, mode="r+")
        stored_keys = output[RECORD_KEYS_DATASET].asstr()[()]
        if len(stored_keys) != len(keys) or (stored_keys != keys).any() or output[REPRESENTATIONS[0]].shape != shape:
            output.close()
            raise ValueError(f"{path} was created for other records or another grid; delete it to start again.")
        return output
    path.parent.mkdir(parents=True, exist_ok=True)
    output = h5py.File(path, mode="w")
    for name in REPRESENTATIONS:
        output.create_dataset(name, shape=shape, dtype=FEATURE_DTYPE, chunks=(1, *shape[1:]))
    output.create_dataset("frequencies_hz", data=grid.frequencies_hz)
    output.create_dataset("times_s", data=grid.times_s)
    output.create_dataset(RECORD_KEYS_DATASET, data=keys, dtype=h5py.string_dtype())
    output.create_dataset(PROCESSED_DATASET, data=np.zeros(len(records), dtype=bool))
    output.create_group(STATISTICS_GROUP)
    for key, value in asdict(config).items():
        if isinstance(value, (bool, int, float, str)):
            output.attrs[key] = value
    return output


def _store_record(output: h5py.File, row: int, processed: ProcessedRecord, config: PreprocessingConfig) -> None:
    """Write the representations and the window statistics of one record (flagged later by ``mark_processed``)."""
    for name in REPRESENTATIONS:
        output[name][row] = power_to_db(processed.power[name], config.reference_power, config.floor_power).astype(
            FEATURE_DTYPE
        )
    statistics = output[STATISTICS_GROUP]
    for key, value in {**asdict(processed.bounds), **processed.statistics}.items():
        if key not in statistics:
            statistics.create_dataset(key, data=np.full(len(output[PROCESSED_DATASET]), np.nan))
        statistics[key][row] = value


def partial_path(features_path: Path) -> Path:
    """Temporary name of a feature file while it is written (renamed to ``features_path`` when complete).

    Args:
        features_path: Final path of the feature file.

    Returns:
        Path with the ``.partial.h5`` suffix.
    """
    return features_path.with_suffix(PARTIAL_SUFFIX)


def mark_processed(output: h5py.File, rows: Sequence[int]) -> None:
    """Flag rows as processed, only after their data are on disk.

    The data of a record are written to chunked datasets, held in the chunk cache of HDF5 until
    they are flushed, while the flags are a small contiguous dataset written at once. Flushing
    the data before setting the flags (and flushing again after) ensures that a run stopped
    abruptly never leaves a row flagged as processed without its data: at worst the rows of the
    last batch are computed again when the run resumes.

    Args:
        output: Feature file open for writing, with the ``processed`` dataset.
        rows: Rows whose data have been written.
    """
    if not len(rows):
        return
    output.flush()
    flags = output[PROCESSED_DATASET][()]
    flags[np.asarray(rows, dtype=int)] = True
    output[PROCESSED_DATASET][...] = flags
    output.flush()


def all_zero_rows(features_path: Path, dataset_name: str, block_records: int = SCAN_BLOCK_RECORDS) -> np.ndarray:
    """Rows of a dataset whose values are all exactly zero.

    Args:
        features_path: Feature file.
        dataset_name: Dataset of shape (records, ...) to scan.
        block_records: Records read at a time.

    Returns:
        Sorted row indices.

    Raises:
        KeyError: If the file has no dataset ``dataset_name``.
    """
    with h5py.File(features_path, mode="r") as stored:
        if dataset_name not in stored:
            raise KeyError(f"{features_path} has no dataset '{dataset_name}'.")
        dataset = stored[dataset_name]
        found = []
        for start in range(0, dataset.shape[0], block_records):
            block = dataset[start:start + block_records].reshape(-1, int(np.prod(dataset.shape[1:])))
            found.append(start + np.flatnonzero(~block.any(axis=1)))
    return np.concatenate(found) if found else np.empty(0, dtype=int)


def unwritten_feature_rows(features_path: Path, block_records: int = SCAN_BLOCK_RECORDS) -> np.ndarray:
    """Rows of a feature file written by ``preprocess_and_store`` with a representation never written.

    A written record always has non-zero decibel values, so a row of zeros in any representation is
    the fill value of a row whose data were lost.

    Args:
        features_path: Feature file written by ``preprocess_and_store``.
        block_records: Records read at a time.

    Returns:
        Sorted row indices.
    """
    rows = [all_zero_rows(features_path, name, block_records) for name in REPRESENTATIONS]
    return np.union1d(*rows)


def reopen_feature_file(features_path: Path, rows: np.ndarray) -> Path:
    """Turn a complete feature file back into an unfinished one, with some rows to compute again.

    The file is renamed to its temporary name and the flags of ``rows`` are cleared, so that the
    function that wrote it, called again with the same arguments, computes only those rows and
    renames the file back.

    Args:
        features_path: Complete feature file.
        rows: Rows to compute again.

    Returns:
        Path of the unfinished file.

    Raises:
        FileNotFoundError: If the feature file does not exist.
        FileExistsError: If an unfinished file with the same name already exists.
        IndexError: If some rows are outside the file.
    """
    temporary_path = partial_path(features_path)
    if not features_path.exists():
        raise FileNotFoundError(f"{features_path} does not exist.")
    if temporary_path.exists():
        raise FileExistsError(f"{temporary_path} already exists; finish or delete it first.")
    with h5py.File(features_path, mode="r+") as stored:
        flags = stored[PROCESSED_DATASET][()]
        rows = np.asarray(rows, dtype=int)
        if len(rows) and (rows.min() < 0 or rows.max() >= len(flags)):
            raise IndexError(f"Rows outside the {len(flags)} records of {features_path}.")
        flags[rows] = False
        stored[PROCESSED_DATASET][...] = flags
    features_path.replace(temporary_path)
    return temporary_path


def reopen_unwritten_rows(features_path: Path, find_rows: Callable[[Path], np.ndarray]) -> np.ndarray:
    """Reopen a complete feature file if some of its rows were never written.

    Args:
        features_path: Feature file (nothing is done if it does not exist).
        find_rows: Function returning the unwritten rows of the file (``unwritten_feature_rows``
            or ``wqu.preprocessing.obspy_features.unwritten_obspy_rows``).

    Returns:
        Rows reopened (empty if the file is missing or complete).
    """
    if not features_path.exists():
        return np.empty(0, dtype=int)
    rows = find_rows(features_path)
    if len(rows):
        reopen_feature_file(features_path, rows)
    return rows


def _statistics_table(output: h5py.File, index: pd.Index) -> pd.DataFrame:
    """Feature index, window bounds and statistics of every record, read from the file."""
    statistics = output[STATISTICS_GROUP]
    table = pd.DataFrame({key: statistics[key][()] for key in statistics}, index=index)
    bound_columns = [field.name for field in fields(WindowBounds)]
    table[bound_columns] = table[bound_columns].astype(int)
    table.insert(0, FEATURE_INDEX_COLUMN, np.arange(len(index)))
    return table


def preprocess_and_store(
    records: pd.DataFrame,
    batch_source: Callable[[pd.DataFrame], Iterable[tuple[pd.DataFrame, np.ndarray]]],
    sampling_rate_hz: float,
    config: PreprocessingConfig,
    tolerance: float,
    output_path: Path,
) -> pd.DataFrame:
    """Compute both representations of every record and store them in decibels; resumable.

    The HDF5 file contains one dataset per representation of shape
    (records, components, frequencies, times) in float16, the grid
    (``frequencies_hz``, ``times_s``) and the preprocessing parameters as
    attributes. Row ``i`` corresponds to the record with ``feature_index == i``
    (the position of the record in ``records``).

    The file is written under a temporary name, with a flag per record and the window
    statistics, and renamed when every record is processed. If the run stops, calling
    the function again with the same records resumes from the records not yet flagged.

    Args:
        records: Records to process (their index is used to match the batches).
        batch_source: Function returning an iterable of (records, traces) for a subset of ``records``.
        sampling_rate_hz: Sampling rate of the stored traces.
        config: Preprocessing configuration.
        tolerance: Zero threshold.
        output_path: HDF5 file to create.

    Returns:
        Table of the stored records with ``feature_index``, window bounds and statistics;
        also written next to the HDF5 file as ``records.csv``.

    Raises:
        RuntimeError: If a record cannot be processed (the message names the record).
    """
    grid = grid_from_config(config)
    positions = pd.Series(np.arange(len(records)), index=records.index)
    temporary_path = partial_path(output_path)
    with _open_feature_file(temporary_path, records, grid, config) as output:
        processed_flags = output[PROCESSED_DATASET][()]
        remaining = records[~processed_flags]
        with tqdm(total=len(records), initial=int(processed_flags.sum()), desc="preprocessing") as progress:
            for batch, traces in batch_source(remaining):
                written_rows: list[int] = []
                try:
                    for (index, record), trace in zip(batch.iterrows(), traces):
                        try:
                            processed = process_record(trace, record, sampling_rate_hz, config, grid, tolerance)
                        except (ValueError, IndexError, ZeroDivisionError) as error:
                            raise RuntimeError(f"Record {index} could not be processed: {error}") from error
                        row = int(positions[index])
                        _store_record(output, row, processed, config)
                        written_rows.append(row)
                        progress.update(1)
                finally:
                    mark_processed(output, written_rows)
        if not output[PROCESSED_DATASET][()].all():
            raise RuntimeError("Some records were not returned by the batch source; the file is left unfinished.")
        table = records.join(_statistics_table(output, records.index))
    temporary_path.replace(output_path)
    table.to_csv(feature_records_path(output_path))
    return table


def feature_records_path(features_path: Path) -> Path:
    """Path of the record table written next to a feature file.

    Args:
        features_path: Feature file written by ``preprocess_and_store``.

    Returns:
        Path of ``records.csv``.
    """
    return features_path.with_name("records.csv")


def read_feature_records(features_path: Path, text_columns: Sequence[str]) -> pd.DataFrame:
    """Read the record table of a feature file with code-like columns as text.

    Args:
        features_path: Feature file written by ``preprocess_and_store``.
        text_columns: Columns to read as strings (``columns.text`` of the configuration).

    Returns:
        Table indexed like the metadata of the records, with ``feature_index`` (defragmented copy,
        so that columns can be added without performance warnings).
    """
    table = read_metadata_csv(feature_records_path(features_path), text_columns)
    return table.set_index(table.columns[0]).rename_axis(None).copy()


def read_features(path: Path, representation: str, rows: np.ndarray) -> tuple[np.ndarray, TimeFrequencyGrid]:
    """Read stored decibel arrays and the grid.

    Args:
        path: Feature file written by ``preprocess_and_store`` (or by
            ``wqu.preprocessing.obspy_features.store_obspy_features`` for ``obspy_spectrogram``).
        representation: One of ``VALID_REPRESENTATIONS``.
        rows: Rows to read (``feature_index`` values).

    Returns:
        Tuple (array of shape (rows, components, frequencies, times) in float32, grid).
    """
    if representation not in VALID_REPRESENTATIONS:
        raise ValueError(f"Unknown representation '{representation}'; expected one of {VALID_REPRESENTATIONS}.")
    order = np.argsort(rows)
    with h5py.File(path, mode="r") as stored:
        values = stored[representation][np.asarray(rows)[order]].astype(np.float32)
        frequencies = stored["frequencies_hz"][()]
        times = stored["times_s"][()]
    restored = np.empty_like(values)
    restored[order] = values
    return restored, grid_from_axes(frequencies, times)
