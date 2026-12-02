"""Records of the ESM flatfile used by Shalabi et al. (2026), matched with ESM25.

The preprocessing script of Shalabi et al. downloads the ESM flatfile with the query
``starttime=2009-01-01&bad-quality=Y&processing-type=MP`` and labels its rows by processing status:
``processed`` records are good, ``bad quality record`` records are bad. The present web service no
longer accepts ``bad-quality``: its equivalent is ``discarded=Y`` (records whose manual processing was
discarded, with status ``discarded``), and ``quality-class`` (default ``BEST`` only) must list all the
classes to return every record. Their training code then keeps
the records with the HNE, HNN and HNZ channels and draws 22,250 records per class at random, without
a seed. The same query rebuilds the pool they drew from (in the present state of ESM), which is
matched here with ESM25 by event, network, station, location and channel code.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

FLATFILE_SEPARATOR = ";"
STATUS_COLUMN = "processing_status"
# Labels of the flatfile rows (1 = bad): processed records are good; the records whose processing was discarded are bad
# ("bad quality record" in the flatfile used by Shalabi et al., "discarded" in the present web service).
STATUS_LABELS: dict[str, int] = {"processed": 0, "bad quality record": 1, "discarded": 1}
QUALITY_CLASS_COLUMN = "quality_class"
# Record key: event, network, station, location and channel code, in the flatfile and in ESM25.
FLATFILE_KEY_COLUMNS: tuple[str, ...] = ("esm_event_id", "network_code", "station_code", "location_code",
                                         "channel_code")
ESM25_KEY_COLUMNS: tuple[str, ...] = ("source_esm_id", "station_network_code", "station_code",
                                      "station_location_code", "station_channel_code")
KEY_COLUMN = "record_key"
KEY_SEPARATOR = "|"
MATCH_COLUMN = "match"
ONLY_FLATFILE = "flatfile only"
ONLY_ESM25 = "ESM25 only"
IN_BOTH = "both"


def read_flatfile(path: Path, key_columns: Sequence[str] = FLATFILE_KEY_COLUMNS) -> pd.DataFrame:
    """Read an ESM flatfile, with the key columns as text.

    Args:
        path: CSV file returned by the flatfile web service (separator ``;``).
        key_columns: Columns read as text (codes such as ``00``).

    Returns:
        Flatfile table.

    Raises:
        KeyError: If a key column or the processing status is missing.
    """
    header = pd.read_csv(path, sep=FLATFILE_SEPARATOR, nrows=0).columns
    missing = [column for column in (*key_columns, STATUS_COLUMN) if column not in header]
    if missing:
        raise KeyError(f"Columns missing from the flatfile {path}: {missing}; columns: {list(header)}")
    return pd.read_csv(path, sep=FLATFILE_SEPARATOR, dtype={column: str for column in key_columns}, low_memory=False)


def flatfile_labels(table: pd.DataFrame, status_labels: Mapping[str, int] = STATUS_LABELS) -> pd.Series:
    """Label of every flatfile row from its processing status (missing for the other statuses).

    Args:
        table: Flatfile table.
        status_labels: Label of each processing status used by Shalabi et al.

    Returns:
        Series of labels (nullable integers), aligned with the table.
    """
    return table[STATUS_COLUMN].map(status_labels).astype("Int64")


def record_keys(table: pd.DataFrame, key_columns: Sequence[str]) -> pd.Series:
    """Key of every record: the key columns as stripped text joined by ``|`` (empty location kept).

    Args:
        table: Table with the key columns.
        key_columns: Event, network, station, location and channel code columns.

    Returns:
        Series of keys, aligned with the table.
    """
    parts = [table[column].astype("string").fillna("").str.strip() for column in key_columns]
    keys = parts[0]
    for part in parts[1:]:
        keys = keys + KEY_SEPARATOR + part
    return keys.rename(KEY_COLUMN)


def unique_by_key(values: pd.Series, keys: pd.Series) -> pd.Series:
    """Values indexed by record key, without the keys that appear more than once (ambiguous).

    Args:
        values: Values aligned with ``keys``.
        keys: Record keys (``record_keys``).

    Returns:
        Series indexed by the keys found exactly once.
    """
    indexed = pd.Series(values.to_numpy(), index=keys.to_numpy(), name=values.name)
    return indexed[~indexed.index.duplicated(keep=False)]


def labels_for_records(records: pd.DataFrame, record_key_columns: Sequence[str], flatfile: pd.DataFrame,
                       flatfile_key_columns: Sequence[str] = FLATFILE_KEY_COLUMNS) -> pd.Series:
    """Label of the flatfile (processing status) of each record of another table, matched by record key.

    Args:
        records: Records to label (for example rows of the ESM25 metadata).
        record_key_columns: Event, network, station, location and channel columns of ``records``.
        flatfile: Flatfile table.
        flatfile_key_columns: The same columns in the flatfile.

    Returns:
        Labels aligned with ``records`` (missing for a record not found, found more than once, or with another
        processing status).
    """
    by_key = unique_by_key(flatfile_labels(flatfile), record_keys(flatfile, flatfile_key_columns))
    return record_keys(records, record_key_columns).map(by_key).astype("Int64").rename("flatfile_label")


def match_records(flatfile_keys: pd.Series, esm25_keys: pd.Series) -> pd.Series:
    """Where each key is found: flatfile only, ESM25 only or both.

    Args:
        flatfile_keys: Keys of the flatfile records.
        esm25_keys: Keys of the ESM25 records.

    Returns:
        Series indexed by key with ``flatfile only``, ``ESM25 only`` or ``both``.
    """
    in_flatfile = pd.Index(flatfile_keys.unique())
    in_esm25 = pd.Index(esm25_keys.unique())
    keys = in_flatfile.union(in_esm25)
    match = pd.Series(IN_BOTH, index=keys, name=MATCH_COLUMN)
    match[~keys.isin(in_esm25)] = ONLY_FLATFILE
    match[~keys.isin(in_flatfile)] = ONLY_ESM25
    return match


def match_counts(keys: pd.Series, labels: pd.Series, match: pd.Series, class_names: Mapping[int, str]) -> pd.DataFrame:
    """Records of a table per class and match category.

    Args:
        keys: Keys of the records of the table.
        labels: Labels of the records, aligned with the keys.
        match: Output of ``match_records``.
        class_names: Mapping from label to class name.

    Returns:
        Table with one row per match category and one column per class, plus the total.
    """
    categories = keys.map(match).rename(MATCH_COLUMN)
    counts = pd.crosstab(categories, labels.map(class_names))
    counts = counts.reindex(columns=list(class_names.values()), fill_value=0)
    counts["total"] = counts.sum(axis=1)
    return counts


def label_agreement(flatfile_labels_by_key: pd.Series, esm25_labels_by_key: pd.Series,
                    class_names: Mapping[int, str]) -> pd.DataFrame:
    """Labels of the records in both tables: flatfile (rows) against ESM25 (columns).

    Args:
        flatfile_labels_by_key: Flatfile labels indexed by key (unique keys).
        esm25_labels_by_key: ESM25 labels indexed by key (unique keys).
        class_names: Mapping from label to class name.

    Returns:
        Contingency table of the records in both tables.
    """
    common = flatfile_labels_by_key.index.intersection(esm25_labels_by_key.index)
    return pd.crosstab(
        flatfile_labels_by_key.loc[common].map(class_names).rename("flatfile label"),
        esm25_labels_by_key.loc[common].map(class_names).rename("ESM25 label"),
    )
