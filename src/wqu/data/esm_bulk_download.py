"""Plan and bookkeeping of the download of every record of the ESM flatfile used by Shalabi et al. (2026).

The records are those of the flatfile query of their preprocessing script (``starttime=2009-01-01``, records
with discarded processing included), labelled by processing status (``wqu.data.esm_flatfile``). They are
downloaded in the order of their script: first every bad record, then every good one, each class in the order of
the flatfile, so that an interrupted download holds the records they downloaded first. The position of each
record in the flatfile and in the download order is kept, to rebuild later any selection by download order.

Each record is saved as ``<year of the event>/<event>_<network>_<station>_<location>_<channel>.h5``: one folder per
year keeps the folders small (directories with very many files are slow on exFAT disks). A record key that
appears in several rows of the flatfile is downloaded once; the number of its rows and whether their labels
agree are kept in the plan.

The outcome of every request is appended to a table, so the download can be stopped and started again: records
with a valid file are skipped, and records whose response was not an HDF5 file (the service has no data for them)
are not requested again unless asked.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import re

import pandas as pd

from wqu.data.esm_eventdata import INVALID_STATUS_PREFIX, STATUS_COLUMN, eventdata_url
from wqu.data.esm_flatfile import FLATFILE_KEY_COLUMNS, KEY_COLUMN, flatfile_labels, record_keys

EVENT_TIME_COLUMN = "event_time"
CHANNEL_COLUMN = "channel_code"
LABEL_COLUMN = "label"
FLATFILE_POSITION_COLUMN = "flatfile_position"
DOWNLOAD_POSITION_COLUMN = "download_position"
KEY_ROWS_COLUMN = "rows_with_key"
LABELS_AGREE_COLUMN = "labels_agree"
YEAR_COLUMN = "event_year"
RELATIVE_PATH_COLUMN = "relative_path"
URL_COLUMN = "url"
RECORD_NAME = "record"
UNKNOWN_YEAR = "unknown_year"
NAME_SEPARATOR = "_"
UNSAFE_NAME_CHARACTERS = re.compile(r"[^A-Za-z0-9.\-]")
FILE_SUFFIX = ".h5"
TIME_COLUMN = "finished"


def record_file_name(key_values: Sequence[str]) -> str:
    """File name of a record (without suffix) from its key values.

    Args:
        key_values: Event, network, station, location and channel code (location may be empty).

    Returns:
        The values joined by ``_``, characters unsafe in file names replaced by ``-``.
    """
    return NAME_SEPARATOR.join(UNSAFE_NAME_CHARACTERS.sub("-", value) for value in key_values)


def event_years(table: pd.DataFrame, time_column: str = EVENT_TIME_COLUMN) -> pd.Series:
    """Year of the event of every row as text, ``unknown_year`` when the time is missing or unreadable.

    Args:
        table: Flatfile table.
        time_column: Column of the event origin time.

    Returns:
        Series of years, aligned with the table.

    Raises:
        KeyError: If the time column is missing.
    """
    if time_column not in table.columns:
        raise KeyError(f"Column {time_column!r} missing from the flatfile.")
    years = pd.to_datetime(table[time_column], errors="coerce", utc=True).dt.year
    return years.astype("Int64").astype("string").fillna(UNKNOWN_YEAR)


def download_plan(flatfile: pd.DataFrame, channels: Sequence[str] | None = None) -> pd.DataFrame:
    """Records of the flatfile to download, one per record key, in the download order of Shalabi et al.

    Only the rows with a label (processed: good, discarded or bad quality: bad) are kept, optionally only those
    of some channels (e.g. ``HN``). For a key found in several rows the first row is kept.

    Args:
        flatfile: Flatfile table (``wqu.data.esm_flatfile.read_flatfile``).
        channels: Band and instrument codes kept, or None for all.

    Returns:
        Table indexed by record name (the file name without suffix), ordered bad first and then good, each in
        flatfile order, with the key columns, the event time, the label, the positions in the flatfile and in the
        download order, the rows with the same key and whether their labels agree, the event year, the path of
        the file relative to the download folder and the URL of the request.

    Raises:
        ValueError: If two records have the same file name.
    """
    # Only the columns used here, so that the wide flatfile is not copied at every step.
    table = pd.DataFrame({**{column: flatfile[column] for column in (*FLATFILE_KEY_COLUMNS, EVENT_TIME_COLUMN)},
                          LABEL_COLUMN: flatfile_labels(flatfile),
                          FLATFILE_POSITION_COLUMN: range(len(flatfile)),
                          KEY_COLUMN: record_keys(flatfile, FLATFILE_KEY_COLUMNS)})
    table = table[table[LABEL_COLUMN].notna()]
    if channels is not None:
        table = table[table[CHANNEL_COLUMN].astype("string").str.strip().isin(list(channels))]
    by_key = table.groupby(KEY_COLUMN)[LABEL_COLUMN]
    table = table.assign(**{KEY_ROWS_COLUMN: by_key.transform("size"),
                            LABELS_AGREE_COLUMN: by_key.transform("nunique") == 1})
    table = table.drop_duplicates(KEY_COLUMN, keep="first")
    table = table.sort_values([LABEL_COLUMN, FLATFILE_POSITION_COLUMN], ascending=[False, True], kind="stable")
    key_values = table[list(FLATFILE_KEY_COLUMNS)].astype("string").fillna("").apply(
        lambda column: column.str.strip())
    names = [record_file_name(values) for values in key_values.itertuples(index=False)]
    years = event_years(table)
    plan = pd.DataFrame({
        **{column: table[column] for column in FLATFILE_KEY_COLUMNS},
        EVENT_TIME_COLUMN: table[EVENT_TIME_COLUMN],
        LABEL_COLUMN: table[LABEL_COLUMN].astype(int),
        FLATFILE_POSITION_COLUMN: table[FLATFILE_POSITION_COLUMN],
        DOWNLOAD_POSITION_COLUMN: range(len(table)),
        KEY_ROWS_COLUMN: table[KEY_ROWS_COLUMN],
        LABELS_AGREE_COLUMN: table[LABELS_AGREE_COLUMN],
        YEAR_COLUMN: years,
        RELATIVE_PATH_COLUMN: [f"{year}/{name}{FILE_SUFFIX}" for year, name in zip(years, names)],
        URL_COLUMN: [eventdata_url(*values) for values in key_values.itertuples(index=False)],
    }).set_axis(pd.Index(names, name=RECORD_NAME))
    if not plan.index.is_unique:
        duplicated = plan.index[plan.index.duplicated()].unique()
        raise ValueError(f"{len(duplicated)} file names are shared by different records, e.g. {list(duplicated[:3])}.")
    return plan


def read_plan(path: Path) -> pd.DataFrame:
    """Read a saved download plan, with the key columns as text.

    Args:
        path: CSV written from ``download_plan``.

    Returns:
        The plan, indexed by record name.
    """
    return pd.read_csv(path, index_col=RECORD_NAME, dtype={column: str for column in FLATFILE_KEY_COLUMNS},
                       keep_default_na=False, na_values={EVENT_TIME_COLUMN: [""]})


def latest_outcomes(path: Path) -> pd.DataFrame:
    """Last outcome of every record in the table appended by the download.

    Args:
        path: CSV of outcomes (one row per request, appended in time order).

    Returns:
        Last row of each record, indexed by record name (empty when the file does not exist yet).
    """
    if not path.is_file():
        return pd.DataFrame(columns=[STATUS_COLUMN]).rename_axis(RECORD_NAME)
    outcomes = pd.read_csv(path, index_col=RECORD_NAME)
    return outcomes[~outcomes.index.duplicated(keep="last")]


def records_to_request(plan: pd.DataFrame, previous: pd.DataFrame, retry_invalid: bool) -> pd.Index:
    """Records of the plan to request in this run, in download order.

    Records with a valid file are not excluded here: their request is skipped by the download itself, which
    checks the file. Records whose last response was not an HDF5 file are excluded unless ``retry_invalid``.

    Args:
        plan: Download plan.
        previous: Last outcome of each record (``latest_outcomes``).
        retry_invalid: Whether to request again the records without data in the service.

    Returns:
        Record names, in the order of the plan.
    """
    if retry_invalid or previous.empty:
        return plan.index
    statuses = previous[STATUS_COLUMN].reindex(plan.index).fillna("").astype(str)
    return plan.index[~statuses.str.startswith(INVALID_STATUS_PREFIX)]


def outcome_counts(outcomes: pd.DataFrame) -> dict[str, int]:
    """Records per outcome (``cached``, ``ok``, ``failed``), without the details of the failures."""
    return outcomes[STATUS_COLUMN].astype(str).str.split(":").str[0].value_counts().to_dict()

