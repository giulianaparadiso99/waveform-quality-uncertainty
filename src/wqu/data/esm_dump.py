"""Records of the ESM 2.0 metadata dump (December 2022) among the downloaded records of the current flatfile.

The dump (``waveform.csv`` of the ESM 2.0 archive, separator ``;``) lists the records of ESM at the end of 2022 with
their state (``processed_code``: 1 manually processed, i.e. good, 9 bad quality record). A downloaded record of the
current flatfile is in the dump when a dump record has its event, network, station, location and band and
instrument code. Some location codes changed since 2022 (e.g. ``00`` became empty): a record without an exact match
is matched ignoring the location only when that key is unique among the unmatched records on both sides, so no
record gets the label of another one.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from wqu.data.esm_bulk_download import EVENT_TIME_COLUMN, LABEL_COLUMN
from wqu.data.esm_flatfile import FLATFILE_KEY_COLUMNS

DUMP_SEPARATOR = ";"
# Columns of waveform.csv, in the order of FLATFILE_KEY_COLUMNS.
DUMP_KEY_COLUMNS: tuple[str, ...] = ("itaca_event_id", "net_code", "station_code", "location_code", "instrument_code")
DUMP_STATE_COLUMN = "processed_code"
# State in the dump to label of the flatfile (0 good, 1 bad); records in other states have no label.
DUMP_STATE_LABELS: dict[str, int] = {"1": 0, "9": 1}
DUMP_LABEL_COLUMN = "dump_label"
LOCATION_COLUMN = FLATFILE_KEY_COLUMNS[3]
KEY_WITHOUT_LOCATION: tuple[str, ...] = tuple(column for column in FLATFILE_KEY_COLUMNS if column != LOCATION_COLUMN)


def read_dump_records(path: Path) -> pd.DataFrame:
    """Labelled records of the dump, with the key columns of the flatfile.

    Args:
        path: ``waveform.csv`` of the ESM 2.0 metadata.

    Returns:
        One row per good or bad record: key columns (text) and ``dump_label`` (0 good, 1 bad).

    Raises:
        FileNotFoundError: If the file does not exist.
        KeyError: If a required column is missing.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: it is waveform.csv of the ESM 2.0 metadata (ESM_20_db.zip).")
    columns = [*DUMP_KEY_COLUMNS, DUMP_STATE_COLUMN]
    table = pd.read_csv(path, sep=DUMP_SEPARATOR, dtype=str, keep_default_na=False,
                        usecols=lambda column: column in columns)
    missing = set(columns) - set(table.columns)
    if missing:
        raise KeyError(f"{path} lacks the columns {sorted(missing)}.")
    labelled = table[table[DUMP_STATE_COLUMN].isin(DUMP_STATE_LABELS)]
    records = labelled[list(DUMP_KEY_COLUMNS)].rename(columns=dict(zip(DUMP_KEY_COLUMNS, FLATFILE_KEY_COLUMNS)))
    records[DUMP_LABEL_COLUMN] = labelled[DUMP_STATE_COLUMN].map(DUMP_STATE_LABELS).astype(int)
    return records.reset_index(drop=True)


def unique_key_rows(table: pd.DataFrame, key: tuple[str, ...]) -> pd.DataFrame:
    """Rows of a table whose key appears only once in it."""
    return table[~table.duplicated(list(key), keep=False)]


def matched_on(records: pd.DataFrame, dump: pd.DataFrame, key: tuple[str, ...]) -> pd.Series:
    """Dump label of the records whose key is unique among the records and among the dump rows.

    Args:
        records: Rows of the plan (key columns), indexed by record name.
        dump: Dump records (``read_dump_records``).
        key: Columns matched.

    Returns:
        Dump label of the matched records, indexed by record name.
    """
    left = unique_key_rows(records[list(key)], key).reset_index()
    right = unique_key_rows(dump[[*key, DUMP_LABEL_COLUMN]], key)
    merged = left.merge(right, on=list(key), how="inner")
    return merged.set_index(records.index.name)[DUMP_LABEL_COLUMN]


def dump_labels(records: pd.DataFrame, dump: pd.DataFrame) -> pd.Series:
    """Dump label of the records of the plan that are in the dump.

    Exact matches first (all key columns); then, among the records and dump rows left, matches ignoring the
    location code. Each match uses only keys unique on both sides.

    Args:
        records: Rows of the plan (with the key columns of the flatfile), indexed by record name.
        dump: Dump records (``read_dump_records``).

    Returns:
        Dump label (0 good, 1 bad) of the matched records, indexed by record name, in the order of ``records``.
    """
    exact = matched_on(records, dump, FLATFILE_KEY_COLUMNS)
    matched_dump = dump.merge(records.loc[exact.index, list(FLATFILE_KEY_COLUMNS)], on=list(FLATFILE_KEY_COLUMNS),
                              how="left", indicator=True)["_merge"].eq("both").to_numpy()
    rest = matched_on(records.drop(index=exact.index), dump[~matched_dump], KEY_WITHOUT_LOCATION)
    labels = pd.concat([exact, rest])
    return labels.reindex(records.index[records.index.isin(labels.index)]).astype(int)


def dump_pool(pool: pd.DataFrame, dump: pd.DataFrame) -> pd.DataFrame:
    """Records of a pool that are in the dump, labelled as in the dump.

    Args:
        pool: Rows of the plan (``wqu.data.shalabi_selection.downloaded_pool``).
        dump: Dump records (``read_dump_records``).

    Returns:
        The matched rows of the pool, in its order, with ``label`` replaced by the dump label and the current
        label kept in ``label_now``.
    """
    labels = dump_labels(pool, dump)
    matched = pool.loc[labels.index].copy()
    matched[f"{LABEL_COLUMN}_now"] = matched[LABEL_COLUMN]
    matched[LABEL_COLUMN] = labels
    return matched


def day_after_last_event(pool: pd.DataFrame) -> str:
    """ISO date of the day after the last event of a pool, to select the same event window in another pool.

    Args:
        pool: Rows of the plan with their event time.

    Returns:
        Date (``YYYY-MM-DD``, UTC).

    Raises:
        ValueError: If no row has a valid event time.
    """
    times = pd.to_datetime(pool[EVENT_TIME_COLUMN], errors="coerce", utc=True).dropna()
    if times.empty:
        raise ValueError("No valid event time in the pool.")
    return (times.max().normalize() + pd.Timedelta(days=1)).date().isoformat()
