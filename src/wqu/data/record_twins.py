"""Records of the same event at the same site ("twins") in the ESM flatfile, and their effect on random splits.

ESM can hold more than one record of an event at a site: several instruments of one station (different
location or channel codes, for example a surface and a borehole accelerometer) or stations of different
networks a few metres apart. Their waveforms, hence their spectrograms, can be nearly identical. A split that
assigns records at random, as the cross-validation of Shalabi et al. (2026) does, puts the twins of many
test records in the training set, where a network can recognize them instead of judging their quality.

A group of twins is defined from the metadata only:

- ``station``: the same event, network and station code (several location or channel codes);
- ``site``: the same event and station coordinates rounded to a number of decimals (stations of the same or
  of different networks at the same site).

The functions measure how many records have twins, whether twins share their label, how similar their peak
ground accelerations are, and the share of test records with a twin in the training set under a random split.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

EVENT_COLUMN = "esm_event_id"
EVENT_TIME_COLUMN = "event_time"
STATION_GROUP_COLUMNS: tuple[str, ...] = (EVENT_COLUMN, "network_code", "station_code")
LATITUDE_COLUMN = "st_latitude"
LONGITUDE_COLUMN = "st_longitude"
GROUP_COLUMN = "twin_group"
GROUP_SIZE_COLUMN = "twin_group_size"
GROUP_SEPARATOR = "|"


def events_before(table: pd.DataFrame, end: pd.Timestamp, time_column: str = EVENT_TIME_COLUMN) -> pd.DataFrame:
    """Records of the events before a date.

    Args:
        table: Flatfile table.
        end: First excluded time.
        time_column: Column with the event time.

    Returns:
        Rows with an event time before ``end``.

    Raises:
        ValueError: If some event times cannot be parsed.
    """
    times = pd.to_datetime(table[time_column], errors="coerce")
    if times.isna().any():
        raise ValueError(f"{int(times.isna().sum())} event times in '{time_column}' cannot be parsed.")
    return table[times < end]


def station_groups(table: pd.DataFrame, columns: Sequence[str] = STATION_GROUP_COLUMNS) -> pd.Series:
    """Group of every record: the same event, network and station code.

    Args:
        table: Flatfile table.
        columns: Columns that define a group.

    Returns:
        Group key of every row, as text.
    """
    return table[list(columns)].astype(str).agg(GROUP_SEPARATOR.join, axis=1)


def site_groups(table: pd.DataFrame, decimals: int, event_column: str = EVENT_COLUMN,
                latitude_column: str = LATITUDE_COLUMN, longitude_column: str = LONGITUDE_COLUMN) -> pd.Series:
    """Group of every record: the same event and station coordinates rounded to ``decimals``.

    Args:
        table: Flatfile table.
        decimals: Decimals of the rounded coordinates (3 decimals: about 100 m).
        event_column: Event column.
        latitude_column: Station latitude column.
        longitude_column: Station longitude column.

    Returns:
        Group key of every row, as text (rows without coordinates get their own group).

    Raises:
        ValueError: If ``decimals`` is negative.
    """
    if decimals < 0:
        raise ValueError("decimals must be non-negative.")
    latitude = table[latitude_column].round(decimals).map(lambda value: f"{value:.{decimals}f}")
    longitude = table[longitude_column].round(decimals).map(lambda value: f"{value:.{decimals}f}")
    keys = table[event_column].astype(str) + GROUP_SEPARATOR + latitude + GROUP_SEPARATOR + longitude
    missing = table[latitude_column].isna() | table[longitude_column].isna()
    return keys.where(~missing, "row" + GROUP_SEPARATOR + table.index.astype(str))


def group_sizes(groups: pd.Series) -> pd.Series:
    """Number of records in the group of every record.

    Args:
        groups: Group key of every row.

    Returns:
        Group size of every row.
    """
    return groups.map(groups.value_counts())


def twin_counts(groups: pd.Series, labels: pd.Series, class_names: dict[int, str]) -> pd.DataFrame:
    """Records with and without twins, per class.

    Args:
        groups: Group key of every row.
        labels: Label of every row.
        class_names: Name of each label.

    Returns:
        Table per class: records, records with at least one twin, their share, and groups with twins.
    """
    sizes = group_sizes(groups)
    rows = {}
    for label, name in class_names.items():
        inside = labels == label
        with_twin = inside & (sizes > 1)
        rows[name] = {
            "records": int(inside.sum()),
            "with a twin": int(with_twin.sum()),
            "share with a twin": float(with_twin.sum() / max(int(inside.sum()), 1)),
        }
    rows["total"] = {
        "records": len(groups),
        "with a twin": int((sizes > 1).sum()),
        "share with a twin": float((sizes > 1).mean()) if len(groups) else 0.0,
    }
    return pd.DataFrame(rows).T


def label_agreement(groups: pd.Series, labels: pd.Series) -> pd.Series:
    """Composition of the groups with twins: all good, all bad, or mixed.

    Args:
        groups: Group key of every row.
        labels: Label of every row (1 = bad).

    Returns:
        Number of groups with twins of each composition.
    """
    per_group = labels.groupby(groups).agg(["size", "min", "max"])
    with_twins = per_group[per_group["size"] > 1]
    composition = np.select([with_twins["max"] == 0, with_twins["min"] == 1], ["all good", "all bad"], "mixed")
    return pd.Series(composition, index=with_twins.index).value_counts().rename("groups")


def twin_log_ratios(groups: pd.Series, values: pd.Series) -> pd.Series:
    """Absolute log10 ratio of a positive value between each record and the first record of its group.

    Args:
        groups: Group key of every row.
        values: Positive value of every row (for example the peak ground acceleration).

    Returns:
        One ratio per record that is not the first of a group with twins (rows with a missing or
        non-positive value left out).
    """
    valid = values.notna() & (values > 0)
    logarithms = np.log10(values[valid])
    valid_groups = groups[valid]
    first = logarithms.groupby(valid_groups).transform("first")
    position = logarithms.groupby(valid_groups).cumcount()
    return (logarithms - first)[position > 0].abs()


def twins_in_training_shares(groups: pd.Series, labels: pd.Series, per_class: int | None, n_folds: int,
                           seed: int, class_names: dict[int, str]) -> pd.DataFrame:
    """Share of test records with a twin in the training set, under a random stratified split.

    Follows the protocol of Shalabi et al.: ``per_class`` records drawn at random per class (all if None),
    stratified folds; for fold i, fold i is the test set, fold i + 1 the validation set and the other folds
    the training set.

    Args:
        groups: Group key of every row.
        labels: Label of every row.
        per_class: Records drawn per class, or None for all.
        n_folds: Number of folds.
        seed: Seed of the draw and of the folds.
        class_names: Name of each label.

    Returns:
        Table per fold and class: test records, share with a twin in the training set and share with a
        twin of the same label in the training set.

    Raises:
        ValueError: If a class has fewer records than ``per_class`` or ``n_folds`` is below 3.
    """
    if n_folds < 3:
        raise ValueError("At least 3 folds are needed (test, validation and training).")
    rng = np.random.default_rng(seed)
    drawn = []
    for label in class_names:
        rows = np.flatnonzero(labels.to_numpy() == label)
        if per_class is not None and len(rows) < per_class:
            raise ValueError(f"Class {class_names[label]} has {len(rows)} records, fewer than {per_class}.")
        drawn.append(rows if per_class is None else rng.choice(rows, size=per_class, replace=False))
    sample = np.concatenate(drawn)
    sample_groups = groups.to_numpy()[sample]
    sample_labels = labels.to_numpy()[sample]
    folds = np.empty(len(sample), dtype=int)
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, test_rows) in enumerate(splitter.split(sample, sample_labels)):
        folds[test_rows] = fold
    records = []
    for fold in range(n_folds):
        test = folds == fold
        training = (folds != fold) & (folds != (fold + 1) % n_folds)
        training_groups = set(sample_groups[training])
        training_pairs = set(zip(sample_groups[training], sample_labels[training]))
        has_twin = np.array([group in training_groups for group in sample_groups[test]])
        has_same_label_twin = np.array([pair in training_pairs
                                        for pair in zip(sample_groups[test], sample_labels[test])])
        for label, name in class_names.items():
            inside = sample_labels[test] == label
            records.append({
                "fold": fold + 1, "class": name, "test records": int(inside.sum()),
                "share with a twin in training": float(has_twin[inside].mean()) if inside.any() else 0.0,
                "share with a same-label twin in training":
                    float(has_same_label_twin[inside].mean()) if inside.any() else 0.0,
            })
    return pd.DataFrame(records)
