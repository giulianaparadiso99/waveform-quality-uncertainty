"""Waveforms downloaded from the ESM event-data web service as in the script of Shalabi et al. (2026).

Their script downloads each record with ``download_h5`` (ESM ``eventdata`` service, converted
acceleration, ASDF file with auxiliary data) and reads it with ``read_h5``: first station of the file,
first trace of each of the first three waveform tags. This module repeats both steps and compares the
downloaded traces with the ESM25 traces of SeisBench used in this project:

- duration and sampling rate of each component;
- agreement of the samples, after resampling the ESM25 segment to the rate of the download and
  aligning the two by cross-correlation (absolute start times are not compared: ESM25 does not store
  them for every record);
- agreement of the images drawn from the two versions.

It also downloads many records (resumable, with retries for unstable connections) and applies a chain of
image steps (``wqu.preprocessing.staged_figures``) to the figures drawn from the downloaded traces, at their
native sampling rate, saving only the output of the last step.

Reading the downloaded files needs ``pyasdf``.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
import http.client
from pathlib import Path
import time

import h5py
import numpy as np
import pandas as pd
import pyasdf
from obspy import Stream, Trace
from PIL import Image
from scipy.signal import correlate
from tqdm.auto import tqdm

from wqu.config import ObspySpectrogramConfig
from wqu.data.remote_datasets import download_file
from wqu.preprocessing.obspy_figure import MIN_WINDOWS, draw_spectrogram_figure, window_count
from wqu.preprocessing.staged_figures import (
    CHAIN_TABLE,
    HAS_FIGURE_COLUMN_FORMAT,
    SAMPLING_RATE_COLUMN,
    ImageStep,
    apply_chain,
    file_name,
    save_image,
    step_folder,
    step_suffix,
    store_records,
)

EVENTDATA_URL_FORMAT = (
    "https://esm-db.eu/esmws/eventdata/1/query?eventid={event}&network={network}&station={station}"
    "&location={location}&channel={channel}*&processing-type=CV&data-type=ACC&add-auxiliary-data=True"
)
N_COMPONENTS = 3
DOWNLOAD_SUFFIX = ".h5"
# Errors of a request that can be transient on an unstable connection (network, timeout, truncated response).
DOWNLOAD_ERRORS = (OSError, http.client.HTTPException)
DEFAULT_DOWNLOAD_RETRIES = 3
DEFAULT_RETRY_WAIT_S = 10.0
STATUS_COLUMN = "status"
CACHED_STATUS = "cached"
DOWNLOADED_STATUS = "ok"
FAILED_STATUS_PREFIX = "failed"
INVALID_STATUS_PREFIX = "failed: not an HDF5 file"
# Characters of an invalid response shown in its status (the service answers some requests with a text message).
RESPONSE_PREVIEW_CHARACTERS = 120
# Records whose figures are drawn per batch (the progress and the table of records done are updated per batch).
DRAWING_BATCH_RECORDS = 64


def eventdata_url(event: str, network: str, station: str, location: str, channel: str) -> str:
    """URL of the converted acceleration of one record, as built by ``download_h5`` of Shalabi et al.

    Args:
        event: ESM event identifier.
        network: Network code.
        station: Station code.
        location: Location code (empty string for none).
        channel: Band and instrument code (e.g. ``HN``); all its components are requested.

    Returns:
        Query URL of the ESM event-data web service.
    """
    return EVENTDATA_URL_FORMAT.format(event=event, network=network, station=station, location=location,
                                       channel=channel)


def read_eventdata_traces(path: Path) -> Stream:
    """Read the first trace of every waveform tag of the first station of a downloaded ASDF file.

    Args:
        path: ASDF file returned by the event-data service.

    Returns:
        Stream with one trace per waveform tag, in the order of the tags.

    Raises:
        ValueError: If the file holds no station or no waveform tag.
    """
    with pyasdf.ASDFDataSet(str(path), mode="r") as dataset:
        stations = dataset.waveforms.list()
        tags = list(dataset.waveform_tags)
        if not stations or not tags:
            raise ValueError(f"{path} holds {len(stations)} stations and {len(tags)} waveform tags.")
        station = dataset.waveforms[stations[0]]
        return Stream(traces=[station[tag][0].copy() for tag in tags])


def read_eventdata(path: Path) -> Stream:
    """Read a downloaded ASDF file as ``read_h5`` of Shalabi et al.

    Args:
        path: ASDF file returned by the event-data service.

    Returns:
        Stream with the first trace of each of the first three waveform tags of the first station.

    Raises:
        ValueError: If the file holds no station or fewer than three waveform tags.
    """
    stream = read_eventdata_traces(path)
    if len(stream) < N_COMPONENTS:
        raise ValueError(f"{path} holds {len(stream)} waveform tags, fewer than {N_COMPONENTS}.")
    return Stream(traces=list(stream)[:N_COMPONENTS])


def trace_with_orientation(stream: Stream, orientation: str) -> Trace:
    """Trace of a stream whose channel code ends with the orientation code.

    Args:
        stream: Downloaded stream.
        orientation: Orientation code (e.g. ``E``, ``N``, ``Z`` or ``1``).

    Returns:
        The matching trace.

    Raises:
        KeyError: If no trace or more than one trace has that orientation.
    """
    matches = [trace for trace in stream if trace.stats.channel.endswith(orientation)]
    if len(matches) != 1:
        raise KeyError(f"{len(matches)} traces with orientation {orientation!r} in "
                       f"{[trace.stats.channel for trace in stream]}.")
    return matches[0]


def aligned_overlap(reference: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Overlapping parts of two signals at the same rate, aligned by the lag of maximum cross-correlation.

    Args:
        reference: First signal.
        candidate: Second signal, at the same sampling rate.

    Returns:
        Tuple (reference part, candidate part, lag in samples of the candidate with respect to the reference).

    Raises:
        ValueError: If a signal is empty or has no variance.
    """
    if reference.size == 0 or candidate.size == 0 or reference.std() == 0 or candidate.std() == 0:
        raise ValueError("Both signals need samples and some variance.")
    centred_reference = reference - reference.mean()
    centred_candidate = candidate - candidate.mean()
    correlation = correlate(centred_reference, centred_candidate, mode="full", method="fft")
    lag = int(np.argmax(correlation)) - (candidate.size - 1)
    reference_start, candidate_start = max(lag, 0), max(-lag, 0)
    length = min(reference.size - reference_start, candidate.size - candidate_start)
    return (reference[reference_start:reference_start + length],
            candidate[candidate_start:candidate_start + length], lag)


def signal_agreement(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    """Agreement of two signals at the same rate, after alignment.

    Args:
        reference: First signal (ESM25 segment resampled to the rate of the download).
        candidate: Second signal (downloaded trace).

    Returns:
        Dictionary with the lag (samples), the overlap as a share of the longer signal, the Pearson
        correlation and the ratio of the standard deviations (candidate / reference) on the overlap.
    """
    first, second, lag = aligned_overlap(reference, candidate)
    return {
        "lag_samples": float(lag),
        "overlap_share": first.size / max(reference.size, candidate.size),
        "correlation": float(np.corrcoef(first, second)[0, 1]),
        "amplitude_ratio": float(second.std() / first.std()),
    }


def image_agreement(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    """Agreement of two images of the same shape.

    Args:
        reference: Stored image.
        candidate: Image drawn from the downloaded trace.

    Returns:
        Dictionary with the mean and largest absolute difference and the Pearson correlation of the pixels.
    """
    difference = np.abs(candidate.astype(np.float64) - reference.astype(np.float64))
    return {
        "image_mean_abs_difference": float(difference.mean()),
        "image_max_abs_difference": float(difference.max()),
        "image_correlation": float(np.corrcoef(reference.ravel(), candidate.ravel())[0, 1]),
    }


def eventdata_path(download_dir: Path, record: object) -> Path:
    """File of a downloaded record.

    Args:
        download_dir: Folder of the downloads.
        record: Index of the record in the ESM25 metadata.

    Returns:
        ``download_dir/<record>.h5``.
    """
    return download_dir / f"{record}{DOWNLOAD_SUFFIX}"


def record_url(record: pd.Series, key_columns: Sequence[str]) -> str:
    """Event-data URL of a record from its event, network, station, location and channel columns.

    Args:
        record: Metadata row.
        key_columns: Event, network, station, location and channel columns, in this order.

    Returns:
        URL of ``eventdata_url`` (a missing location becomes empty).
    """
    return eventdata_url(*(str(record[column]) if pd.notna(record[column]) else "" for column in key_columns))


def is_valid_download(path: Path) -> bool:
    """Whether a downloaded file exists and is an HDF5 file (the ASDF format is HDF5).

    Args:
        path: Downloaded file.

    Returns:
        True for an existing HDF5 file.
    """
    return path.is_file() and h5py.is_hdf5(path)


def response_preview(path: Path) -> str:
    """Start of a downloaded file that is not HDF5, as text (the message of the service, if any).

    Args:
        path: Downloaded file.

    Returns:
        Its first characters on one line, or a note if it is empty.
    """
    content = path.read_bytes()[:RESPONSE_PREVIEW_CHARACTERS]
    text = content.decode("utf-8", errors="replace").replace("\n", " ").strip()
    return text if text else "empty response"


def download_record(url: str, path: Path, *, timeout_s: float, method: str, retries: int = DEFAULT_DOWNLOAD_RETRIES,
                    retry_wait_s: float = DEFAULT_RETRY_WAIT_S) -> dict[str, object]:
    """Download one record unless it already has a valid file, retrying the requests that fail.

    The file is written under a temporary name and renamed when complete, so an interrupted run leaves no
    partial file. A response that is not an HDF5 file (the service answers some requests with a text message or
    an empty response) is deleted and reported with its first characters, without new attempts; an existing
    file that is not HDF5 (from an earlier run) is deleted and requested again.

    Args:
        url: Event-data URL of the record.
        path: Destination file.
        timeout_s: Timeout of each request.
        method: HTTP method of the service.
        retries: Further attempts after a failed request (network errors and timeouts).
        retry_wait_s: Wait before the first new attempt (doubled at each attempt).

    Returns:
        Outcome: status (``cached``, ``ok``, ``failed: <error>`` or ``failed: not an HDF5 file: <start of the
        response>``), attempts, seconds and megabytes.

    Raises:
        ValueError: If ``retries`` is negative.
    """
    if retries < 0:
        raise ValueError("retries must be non-negative.")
    if path.exists() and not is_valid_download(path):
        path.unlink()
    started = time.perf_counter()
    status, attempts = CACHED_STATUS, 0
    while not path.exists():
        attempts += 1
        try:
            download_file(url, path, timeout_s=timeout_s, method=method, show_progress=False)
        except DOWNLOAD_ERRORS as error:
            if attempts > retries:
                status = f"{FAILED_STATUS_PREFIX}: {type(error).__name__}: {error}"
                break
            time.sleep(retry_wait_s * 2 ** (attempts - 1))
            continue
        if is_valid_download(path):
            status = DOWNLOADED_STATUS
        else:
            status = f"{INVALID_STATUS_PREFIX}: {response_preview(path)}"
            path.unlink()
            break
    return {STATUS_COLUMN: status, "attempts": attempts, "seconds": time.perf_counter() - started,
            "megabytes": path.stat().st_size / 1e6 if path.exists() else np.nan}


def download_to_paths(urls: pd.Series, paths: pd.Series, *, timeout_s: float, method: str,
                      retries: int = DEFAULT_DOWNLOAD_RETRIES, retry_wait_s: float = DEFAULT_RETRY_WAIT_S,
                      workers: int = 1) -> pd.DataFrame:
    """Download many records with ``download_record``, ``workers`` requests at a time.

    Args:
        urls: Event-data URL of each record, indexed by record.
        paths: Destination file of each record, with the same index.
        timeout_s: Timeout of each request.
        method: HTTP method of the service.
        retries: Further attempts after a failed request.
        retry_wait_s: Wait before the first new attempt (doubled at each attempt).
        workers: Requests sent at the same time (threads).

    Returns:
        Outcome table of ``download_record``, indexed by record in the order of ``urls``.

    Raises:
        ValueError: If the indexes differ or are not unique, two records share a file, or ``workers`` is not
            positive.
    """
    if not urls.index.equals(paths.index) or not urls.index.is_unique:
        raise ValueError("urls and paths must have the same unique index.")
    if not paths.is_unique:
        raise ValueError("Two records share the same destination file.")
    if workers < 1:
        raise ValueError("workers must be positive.")
    download = partial(download_record, timeout_s=timeout_s, method=method, retries=retries,
                       retry_wait_s=retry_wait_s)
    outcomes: dict[object, dict[str, object]] = {}
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as executor, \
            tqdm(total=len(urls), desc="downloads") as progress:
        futures = {executor.submit(download, url, Path(paths[record])): record for record, url in urls.items()}
        for future in as_completed(futures):
            outcome = future.result()
            outcomes[futures[future]] = outcome
            failed += str(outcome[STATUS_COLUMN]).startswith(FAILED_STATUS_PREFIX)
            progress.update()
            progress.set_postfix(failed=failed)
    return pd.DataFrame.from_dict(outcomes, orient="index").reindex(urls.index).rename_axis("record")


def download_records(records: pd.DataFrame, key_columns: Sequence[str], download_dir: Path, *, timeout_s: float,
                     method: str, retries: int = DEFAULT_DOWNLOAD_RETRIES,
                     retry_wait_s: float = DEFAULT_RETRY_WAIT_S, workers: int = 1) -> pd.DataFrame:
    """Download the records of a metadata table into ``download_dir/<record>.h5`` (see ``download_record``).

    Running the function again requests only the records without a valid file.

    Args:
        records: Metadata rows of the records.
        key_columns: Event, network, station, location and channel columns, in this order.
        download_dir: Folder of the downloads.
        timeout_s: Timeout of each request.
        method: HTTP method of the service.
        retries: Further attempts after a failed request (network errors and timeouts).
        retry_wait_s: Wait before the first new attempt (doubled at each attempt).
        workers: Requests sent at the same time.

    Returns:
        Table per record: status, attempts, seconds and megabytes (see ``download_record``).
    """
    urls = pd.Series({index: record_url(record, key_columns) for index, record in records.iterrows()},
                     index=records.index, dtype=object)
    paths = pd.Series([eventdata_path(download_dir, index) for index in records.index], index=records.index)
    return download_to_paths(urls, paths, timeout_s=timeout_s, method=method, retries=retries,
                             retry_wait_s=retry_wait_s, workers=workers)

def eventdata_figures(path: Path, record: pd.Series, *, settings: ObspySpectrogramConfig,
                      components: Sequence[str], orientation_columns: Sequence[str]
                      ) -> tuple[dict[str, float | bool], dict[str, np.ndarray]]:
    """Draw the whole ObsPy figure of each component of a downloaded record, at its native sampling rate.

    All the traces of the file are read (not only the first three tags, as ``read_eventdata``); the component
    of each name is the trace whose channel ends with the orientation code of the record (as in the ESM25
    metadata). A component without such trace, or too short for a spectrogram, has no figure.

    Args:
        path: Downloaded file.
        record: Metadata row of the record.
        settings: Figure settings.
        components: Name of each component.
        orientation_columns: Metadata column with the orientation code of each component.

    Returns:
        Tuple (row of the figures table: sampling rate of the traces and whether each component has a figure;
        RGBA pixels of the figure of each component with a figure).
    """
    stream = read_eventdata_traces(path)
    row: dict[str, float | bool] = {SAMPLING_RATE_COLUMN: float(stream[0].stats.sampling_rate)}
    pixels: dict[str, np.ndarray] = {}
    for component, orientation_column in zip(components, orientation_columns):
        try:
            trace = trace_with_orientation(stream, str(record[orientation_column]))
        except KeyError:
            row[HAS_FIGURE_COLUMN_FORMAT.format(component)] = False
            continue
        samples = trace.data.astype(np.float64)
        drawn = window_count(len(samples), settings) >= MIN_WINDOWS
        row[HAS_FIGURE_COLUMN_FORMAT.format(component)] = drawn
        if drawn:
            pixels[component], _ = draw_spectrogram_figure(samples, float(trace.stats.sampling_rate), settings)
    return row, pixels


def draw_eventdata_chain(path: Path, record: pd.Series, *, steps: tuple[ImageStep, ...], output_dir: Path,
                         suffix: str, **drawing: object) -> dict[str, float | bool]:
    """Draw the figures of a downloaded record in memory, apply a chain of steps and save only its last output.

    Args:
        path: Downloaded file.
        record: Metadata row of the record (its name is the record index).
        steps: Steps in order.
        output_dir: Folder of the outputs of the last step.
        suffix: File suffix of the outputs.
        **drawing: Keyword arguments of ``eventdata_figures``.

    Returns:
        Row of the figures table of the record.
    """
    row, pixels = eventdata_figures(path, record, **drawing)
    for component, rgba in pixels.items():
        save_image(apply_chain(Image.fromarray(rgba), steps), output_dir / file_name(record.name, component, suffix))
    return row


def store_file_chain_outputs(records: pd.DataFrame, paths: pd.Series, settings: ObspySpectrogramConfig,
                             stage_dir: Path, components: Sequence[str], orientation_columns: Sequence[str],
                             steps: Sequence[ImageStep], png_from_step: int | None
                             ) -> tuple[Path, str, pd.DataFrame]:
    """Apply a chain of image steps to the figures of downloaded files, saving only its last step (resumable).

    As ``wqu.preprocessing.staged_figures.store_chain_outputs``, with the traces read from downloaded ASDF files
    at their native sampling rate instead of the ESM25 traces.

    Args:
        records: Rows of the records, with the orientation columns.
        paths: Downloaded file of each record, with the index of ``records``.
        settings: Figure settings (``workers`` processes draw the figures).
        stage_dir: Folder of the stages of these records.
        components: Name of each component.
        orientation_columns: Column with the orientation code of each component.
        steps: Steps in order (at least one).
        png_from_step: First step (from 1) saved as PNG, as in ``apply_steps``.

    Returns:
        Tuple (folder of the outputs, their file suffix, table of the records done).

    Raises:
        FileNotFoundError: If some records have no valid downloaded file.
        ValueError: If there are no steps or a record has no path.
    """
    if not steps:
        raise ValueError("A chain needs at least one step.")
    without_path = records.index.difference(paths.index)
    if len(without_path):
        raise ValueError(f"{len(without_path)} records without a file path, e.g. {list(without_path[:5])}.")
    missing = [index for index in records.index if not is_valid_download(Path(paths[index]))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} records without a valid downloaded file, e.g. {missing[:5]}.")
    output_dir = step_folder(stage_dir, steps)
    suffix = step_suffix(len(steps), png_from_step)
    output_dir.mkdir(parents=True, exist_ok=True)

    def batch_source(selected: pd.DataFrame) -> Iterator[tuple[pd.DataFrame, list[Path]]]:
        for start in range(0, len(selected), DRAWING_BATCH_RECORDS):
            batch = selected.iloc[start:start + DRAWING_BATCH_RECORDS]
            yield batch, [Path(paths[index]) for index in batch.index]

    worker = partial(draw_eventdata_chain, steps=tuple(steps), output_dir=output_dir, suffix=suffix,
                     settings=settings, components=tuple(components), orientation_columns=tuple(orientation_columns))
    table = store_records(records, batch_source, worker, output_dir / CHAIN_TABLE, settings.workers,
                          f"downloaded records, {len(steps)} steps")
    return output_dir, suffix, table


def store_eventdata_chain_outputs(records: pd.DataFrame, download_dir: Path, settings: ObspySpectrogramConfig,
                                  stage_dir: Path, components: Sequence[str], orientation_columns: Sequence[str],
                                  steps: Sequence[ImageStep], png_from_step: int | None
                                  ) -> tuple[Path, str, pd.DataFrame]:
    """``store_file_chain_outputs`` for records downloaded as ``download_dir/<record>.h5`` (``download_records``).

    Args:
        records: Metadata rows of downloaded records.
        download_dir: Folder of the downloads.
        settings: Figure settings (``workers`` processes draw the figures).
        stage_dir: Folder of the stages of the downloaded records.
        components: Name of each component.
        orientation_columns: Metadata column with the orientation code of each component.
        steps: Steps in order (at least one).
        png_from_step: First step (from 1) saved as PNG, as in ``apply_steps``.

    Returns:
        Tuple (folder of the outputs, their file suffix, table of the records done).
    """
    paths = pd.Series([eventdata_path(download_dir, index) for index in records.index], index=records.index)
    return store_file_chain_outputs(records, paths, settings, stage_dir, components, orientation_columns, steps,
                                    png_from_step)
