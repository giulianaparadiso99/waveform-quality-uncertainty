"""Time windows and update times of the converted traces stored in downloaded ESM files.

Every file of the ESM event-data service (ASDF, ``processing-type=CV``) holds, for each component, the converted
acceleration in ``Waveforms/<NET.STA>/<NET.STA.LOC.CHA>__<start>__<end>__<tag>`` and its header in
``AuxiliaryData/Headers/<NET_STA>/<loc>_<cha>_<event>_acc_cv``. The header attribute ``time_stamp``
(``YYYYMMDD_HHMMSS.fff``) is the time of the last update of the trace in ESM: a trace updated after a given date may
differ from the one served before it. Start and end times come from the dataset names, so no sample is read.
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import pandas as pd
from tqdm.auto import tqdm

WAVEFORMS_GROUP = "Waveforms"
HEADERS_GROUP = "AuxiliaryData/Headers"
TRACE_NAME_SEPARATOR = "__"
HEADER_NAME_SEPARATOR = "_"
CONVERTED_TAG = "acc_cv"
TIME_STAMP_ATTRIBUTE = "time_stamp"
TIME_STAMP_FORMAT = "%Y%m%d_%H%M%S.%f"

RECORD_COLUMN = "record"
CHANNEL_COLUMN = "channel"
START_COLUMN = "start"
END_COLUMN = "end"
TIME_STAMP_COLUMN = "cv_time_stamp"
STATUS_COLUMN = "status"
READ_STATUS = "read"
MISSING_STATUS = "missing file"
NO_TRACE_STATUS = "no converted trace"
COMPONENT_COLUMNS = (CHANNEL_COLUMN, START_COLUMN, END_COLUMN, TIME_STAMP_COLUMN)


def converted_windows(file: h5py.File, tag: str = CONVERTED_TAG) -> dict[str, tuple[str, str]]:
    """Start and end time of every trace with a given tag, read from the dataset names.

    Args:
        file: Open ASDF file.
        tag: Ending of the dataset names to keep (converted acceleration by default).

    Returns:
        Channel code (e.g. ``HNE``) to (start, end), as written in the names (UTC, ISO format).
    """
    windows: dict[str, tuple[str, str]] = {}
    for station in file.get(WAVEFORMS_GROUP, {}).values():
        for name in station:
            parts = name.split(TRACE_NAME_SEPARATOR)
            if len(parts) == 4 and parts[3].endswith(tag):
                windows[parts[0].split(".")[-1]] = (parts[1], parts[2])
    return windows


def converted_time_stamps(file: h5py.File, tag: str = CONVERTED_TAG) -> dict[str, str]:
    """Update time of the header of every trace with a given tag.

    Args:
        file: Open ASDF file.
        tag: Ending of the header names to keep (converted acceleration by default).

    Returns:
        Channel code in upper case to the ``time_stamp`` attribute (empty text when the attribute is missing).
    """
    stamps: dict[str, str] = {}
    for station in file.get(HEADERS_GROUP, {}).values():
        for name, header in station.items():
            if not name.endswith(tag):
                continue
            channel = name.split(HEADER_NAME_SEPARATOR)[1].upper()
            stamp = header.attrs.get(TIME_STAMP_ATTRIBUTE, "")
            stamps[channel] = stamp.decode() if isinstance(stamp, bytes) else str(stamp)
    return stamps


def record_components(path: Path) -> list[dict[str, str]]:
    """Window and update time of each converted component of one downloaded file.

    Args:
        path: Downloaded ASDF file.

    Returns:
        One dictionary per component (channel, start, end, update time, status); a single row with an empty channel
        and the reason when the file is missing or holds no converted trace.
    """
    if not path.is_file():
        return [{CHANNEL_COLUMN: "", STATUS_COLUMN: MISSING_STATUS}]
    with h5py.File(path, "r") as file:
        windows = converted_windows(file)
        stamps = converted_time_stamps(file)
    if not windows:
        return [{CHANNEL_COLUMN: "", STATUS_COLUMN: NO_TRACE_STATUS}]
    return [{CHANNEL_COLUMN: channel, START_COLUMN: start, END_COLUMN: end,
             TIME_STAMP_COLUMN: stamps.get(channel, ""), STATUS_COLUMN: READ_STATUS}
            for channel, (start, end) in sorted(windows.items())]


def _named_components(item: tuple[str, Path]) -> list[dict[str, str]]:
    """Components of one file, each tagged with the record name (picklable helper of ``scan_components``)."""
    record, path = item
    return [{RECORD_COLUMN: record, **row} for row in record_components(path)]


def scan_components(paths: pd.Series, workers: int = 1, chunk_size: int = 64) -> pd.DataFrame:
    """Windows and update times of the converted components of many downloaded files.

    Args:
        paths: File path of each record, indexed by record name.
        workers: Processes reading the files.
        chunk_size: Files handed to a process at a time.

    Returns:
        One row per component (or per unreadable record), with the record name, channel, start and end times
        (timestamps), update time (timestamp, missing when absent) and status.
    """
    items: Iterable[tuple[str, Path]] = list(zip(paths.index, map(Path, paths)))
    rows: list[dict[str, str]] = []
    progress = dict(total=len(paths), desc="headers", unit="file")
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in tqdm(pool.map(_named_components, items, chunksize=chunk_size), **progress):
                rows.extend(result)
    else:
        for item in tqdm(items, **progress):
            rows.extend(_named_components(item))
    table = pd.DataFrame(rows).reindex(columns=[RECORD_COLUMN, *COMPONENT_COLUMNS, STATUS_COLUMN])
    for column in (START_COLUMN, END_COLUMN):
        table[column] = pd.to_datetime(table[column], errors="coerce")
    table[TIME_STAMP_COLUMN] = pd.to_datetime(table[TIME_STAMP_COLUMN], format=TIME_STAMP_FORMAT, errors="coerce")
    return table
