"""Selection of the downloaded ESM records as in the experiments of Shalabi et al. (2026).

Their training code keeps only the records with the three channels HNE, HNN and HNZ (records missing one image are
dropped) and uses 22,250 records per class. Here the records are taken from the download of the whole flatfile
(``wqu.data.esm_bulk_download``) in download order, class by class (flatfile order within each class), until the
requested number of complete records per class is reached, optionally only for events before a given time (the date
of their download is not known: their thesis is of the academic year 2023/2024). The same functions give a random selection when the pool is first put in a random order
(``random_order``): the first complete records of each class in that order are a random draw among the complete
records, as the draw of their training code (``random.sample``) among the records in its folders.

Whether a record is complete is read from the names of the waveforms in its ASDF file (``h5py``, without reading
the samples), so the scan is fast; its result is cached in a table, so that a larger selection or a new run reuses
the records already scanned.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import h5py
import pandas as pd
from tqdm.auto import tqdm

from wqu.data.download_order import ordered_selection
from wqu.data.esm_bulk_download import (
    CHANNEL_COLUMN,
    DOWNLOAD_POSITION_COLUMN,
    EVENT_TIME_COLUMN,
    LABEL_COLUMN,
    RELATIVE_PATH_COLUMN,
)
from wqu.data.esm_eventdata import CACHED_STATUS, DOWNLOADED_STATUS, STATUS_COLUMN

SHALABI_CHANNELS: tuple[str, ...] = ("HNE", "HNN", "HNZ")
# Components of the images, named by orientation code, and the column holding each code in the selection table.
COMPONENTS: tuple[str, ...] = ("E", "N", "Z")
ORIENTATION_COLUMNS: tuple[str, ...] = tuple(f"orientation_{component}" for component in COMPONENTS)
WAVEFORMS_GROUP = "Waveforms"
TRACE_NAME_SEPARATOR = "__"
CHANNELS_COLUMN = "channels"
COMPLETE_COLUMN = "complete"
RECORD_NAME_COLUMN = "record_name"
PATH_COLUMN = "path"
SELECTION_INDEX = "record"
CHANNEL_SEPARATOR = " "
DEFAULT_SCAN_BLOCK = 1000


def downloaded_pool(plan: pd.DataFrame, outcomes: pd.DataFrame, channel_code: str,
                    events_before: str | None) -> pd.DataFrame:
    """Records of the plan with a valid download, of one band and instrument code, in download order.

    Args:
        plan: Download plan (``wqu.data.esm_bulk_download.read_plan``).
        outcomes: Last outcome of each record (``latest_outcomes``).
        channel_code: Band and instrument code kept (``HN`` for Shalabi et al.).
        events_before: Keep only the events before this time (ISO date, UTC), or None for all.

    Returns:
        Rows of the plan, ordered by download position.
    """
    statuses = outcomes[STATUS_COLUMN].reindex(plan.index).fillna("").astype(str)
    pool = plan[statuses.isin([DOWNLOADED_STATUS, CACHED_STATUS])]
    pool = pool[pool[CHANNEL_COLUMN].astype(str).str.strip() == channel_code]
    if events_before is not None:
        times = pd.to_datetime(pool[EVENT_TIME_COLUMN], errors="coerce", utc=True)
        pool = pool[times < pd.Timestamp(events_before, tz="UTC")]
    return pool.sort_values(DOWNLOAD_POSITION_COLUMN)


def random_order(pool: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Records of a pool in a random order, the same for the same seed.

    Args:
        pool: Records (``downloaded_pool``).
        seed: Seed of the order.

    Returns:
        The rows of the pool, shuffled.
    """
    return pool.sample(frac=1.0, random_state=seed)


def file_channels(path: Path) -> tuple[str, ...]:
    """Channel codes of the waveforms of the first station of an ASDF file, read from the dataset names.

    Args:
        path: Downloaded ASDF file.

    Returns:
        Sorted channel codes (empty if the file holds no waveform).
    """
    with h5py.File(path, "r") as file:
        waveforms = file.get(WAVEFORMS_GROUP)
        if waveforms is None or len(waveforms) == 0:
            return ()
        station = waveforms[sorted(waveforms)[0]]
        names = [name.split(TRACE_NAME_SEPARATOR)[0] for name in station if TRACE_NAME_SEPARATOR in name]
    return tuple(sorted({name.split(".")[-1] for name in names}))


def read_scan(path: Path) -> pd.DataFrame:
    """Cached channel scan (empty if not computed yet), indexed by record name."""
    if not path.is_file():
        return pd.DataFrame(columns=[CHANNELS_COLUMN, COMPLETE_COLUMN]).rename_axis(RECORD_NAME_COLUMN)
    return pd.read_csv(path, index_col=RECORD_NAME_COLUMN, keep_default_na=False,
                       dtype={CHANNELS_COLUMN: str, COMPLETE_COLUMN: bool})


def scan_records(pool: pd.DataFrame, waveforms_dir: Path, channels: Sequence[str]) -> pd.DataFrame:
    """Channels of the files of some records and whether they hold all the required channels.

    Args:
        pool: Rows of the records (plan rows, with the relative path of their file).
        waveforms_dir: Folder of the downloaded files.
        channels: Channels a record must hold to be complete.

    Returns:
        Table indexed by record name: channels found (space separated) and completeness.
    """
    rows = {}
    for name, relative_path in tqdm(pool[RELATIVE_PATH_COLUMN].items(), total=len(pool), desc="channel scan"):
        found = file_channels(waveforms_dir / relative_path)
        rows[name] = {CHANNELS_COLUMN: CHANNEL_SEPARATOR.join(found), COMPLETE_COLUMN: set(channels) <= set(found)}
    return pd.DataFrame.from_dict(rows, orient="index", columns=[CHANNELS_COLUMN, COMPLETE_COLUMN]).rename_axis(
        RECORD_NAME_COLUMN)


def extended_scan(scan: pd.DataFrame, rows: pd.DataFrame, waveforms_dir: Path, channels: Sequence[str],
                  scan_path: Path) -> pd.DataFrame:
    """Scan the records of some rows not in the cached scan yet, and save the extended scan.

    Args:
        scan: Cached scan (``read_scan``).
        rows: Rows of the records to have in the scan.
        waveforms_dir: Folder of the downloaded files.
        channels: Channels a record must hold to be complete.
        scan_path: CSV of the cached scan (rewritten when records are added).

    Returns:
        The scan with the records of ``rows`` added.
    """
    new = rows[~rows.index.isin(scan.index)]
    if new.empty:
        return scan
    scan = pd.concat([scan, scan_records(new, waveforms_dir, channels)]).astype(
        {CHANNELS_COLUMN: str, COMPLETE_COLUMN: bool})
    scan_path.parent.mkdir(parents=True, exist_ok=True)
    scan.to_csv(scan_path)
    return scan


def complete_in_order(pool: pd.DataFrame, waveforms_dir: Path, counts: Mapping[int, int], scan_path: Path,
                      channels: Sequence[str] = SHALABI_CHANNELS, block_records: int = DEFAULT_SCAN_BLOCK
                      ) -> pd.DataFrame:
    """Scan the records of each class in the order of the pool until enough of them are complete, caching the scan.

    Args:
        pool: Records in the order of the scan: download order (``downloaded_pool``) or a random order
            (``random_order``).
        waveforms_dir: Folder of the downloaded files.
        counts: Complete records needed per label.
        scan_path: CSV of the cached scan (read and extended).
        channels: Channels a record must hold to be complete.
        block_records: Records scanned between two saves of the cache.

    Returns:
        Scan of the records of the pool scanned so far (cache included), indexed by record name.

    Raises:
        ValueError: If a class has fewer complete records than requested in the whole pool.
    """
    scan = read_scan(scan_path)
    for label, count in counts.items():
        rows = pool[pool[LABEL_COLUMN] == label]
        for start in range(0, len(rows), block_records):
            scanned = scan.reindex(rows.index[:start])
            if int(scanned[COMPLETE_COLUMN].fillna(False).astype(bool).sum()) >= count:
                break
            scan = extended_scan(scan, rows.iloc[start:start + block_records], waveforms_dir, channels, scan_path)
        complete = int(scan.reindex(rows.index)[COMPLETE_COLUMN].fillna(False).astype(bool).sum())
        if complete < count:
            raise ValueError(f"Label {label}: {complete:,} complete records in the pool, {count:,} requested.")
    return scan.loc[scan.index.isin(pool.index)]


def scan_pool(pool: pd.DataFrame, waveforms_dir: Path, scan_path: Path, channels: Sequence[str] = SHALABI_CHANNELS,
              block_records: int = DEFAULT_SCAN_BLOCK) -> pd.DataFrame:
    """Scan every record of a pool, caching the scan.

    Args:
        pool: Records to scan.
        waveforms_dir: Folder of the downloaded files.
        scan_path: CSV of the cached scan (read and extended).
        channels: Channels a record must hold to be complete.
        block_records: Records scanned between two saves of the cache.

    Returns:
        Scan of the records of the pool, indexed by record name.
    """
    scan = read_scan(scan_path)
    for start in range(0, len(pool), block_records):
        scan = extended_scan(scan, pool.iloc[start:start + block_records], waveforms_dir, channels, scan_path)
    return scan.loc[scan.index.isin(pool.index)]


def complete_counts(pool: pd.DataFrame, scan: pd.DataFrame) -> pd.Series:
    """Complete records of each class of a pool.

    Args:
        pool: Records with their label.
        scan: Scan holding every record of the pool (``scan_pool``).

    Returns:
        Number of complete records per label.

    Raises:
        ValueError: If some records of the pool are not in the scan.
    """
    not_scanned = pool.index.difference(scan.index)
    if len(not_scanned):
        raise ValueError(f"{len(not_scanned):,} records of the pool are not in the scan: run scan_pool first.")
    complete = scan.loc[pool.index, COMPLETE_COLUMN].astype(bool)
    return pool.loc[complete, LABEL_COLUMN].value_counts().sort_index()


def ordered_complete_selection(pool: pd.DataFrame, scan: pd.DataFrame, counts: Mapping[int, int]) -> pd.DataFrame:
    """First complete records of each class in the order of the pool.

    Args:
        pool: Records in the order used by ``complete_in_order``.
        scan: Channel scan of the pool (``complete_in_order``).
        counts: Records per label.

    Returns:
        The selected rows of the pool, in download order.
    """
    complete = scan.index[scan[COMPLETE_COLUMN].astype(bool)]
    selected = ordered_selection(pool[pool.index.isin(complete)], LABEL_COLUMN, counts)
    return selected.sort_values(DOWNLOAD_POSITION_COLUMN)


def selection_table(selected: pd.DataFrame, waveforms_dir: Path) -> pd.DataFrame:
    """Table of the selected records for drawing and export, indexed by their download position (an integer).

    Args:
        selected: Selected rows of the plan.
        waveforms_dir: Folder of the downloaded files.

    Returns:
        Table with the record name, label, event time, path of the file and orientation code of each component.
    """
    table = pd.DataFrame({
        RECORD_NAME_COLUMN: selected.index,
        LABEL_COLUMN: selected[LABEL_COLUMN].astype(int).to_numpy(),
        EVENT_TIME_COLUMN: selected[EVENT_TIME_COLUMN].to_numpy(),
        PATH_COLUMN: [str(waveforms_dir / relative) for relative in selected[RELATIVE_PATH_COLUMN]],
        **{column: component for column, component in zip(ORIENTATION_COLUMNS, COMPONENTS)},
    }, index=pd.Index(selected[DOWNLOAD_POSITION_COLUMN].astype(int).to_numpy(), name=SELECTION_INDEX))
    return table


def save_selection(selection: pd.DataFrame, path: Path) -> None:
    """Save a selection table, or check that the saved one holds the same records.

    The drawing script and the export read the saved table, so a selection is never replaced silently.

    Args:
        selection: Selection table (``selection_table``).
        path: CSV of the selection.

    Raises:
        ValueError: If the file holds another selection.
    """
    if path.is_file():
        saved = pd.read_csv(path, index_col=SELECTION_INDEX).index
        if not saved.equals(selection.index):
            raise ValueError(f"{path} holds another selection: delete it (and its images) to save this one.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    selection.to_csv(path)
