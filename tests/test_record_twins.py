"""Tests of the twins of the ESM flatfile records."""

import numpy as np
import pandas as pd
import pytest

from wqu.data.record_twins import (
    events_before,
    group_sizes,
    label_agreement,
    site_groups,
    station_groups,
    twins_in_training_shares,
    twin_counts,
    twin_log_ratios,
)

CLASS_NAMES = {0: "good", 1: "bad"}


@pytest.fixture()
def table() -> pd.DataFrame:
    """Six records: a station with two location codes (event 1), a site shared by two networks (event 2)."""
    return pd.DataFrame({
        "esm_event_id": ["E1", "E1", "E1", "E2", "E2", "E3"],
        "event_time": ["2015-01-01", "2015-01-01", "2015-01-01", "2023-06-01", "2023-06-01", "2024-02-01"],
        "network_code": ["IT", "IT", "IV", "IT", "IV", "IT"],
        "station_code": ["AAA", "AAA", "BBB", "CCC", "DDD", "AAA"],
        "st_latitude": [42.00001, 42.00001, 43.0, 44.10002, 44.10004, 42.00001],
        "st_longitude": [13.0, 13.0, 12.0, 11.5, 11.50003, 13.0],
        "rotd50_pga": [10.0, 11.0, 5.0, 20.0, 200.0, 7.0],
        "label": [0, 0, 1, 0, 1, 0],
    })


def test_events_before(table: pd.DataFrame) -> None:
    assert len(events_before(table, pd.Timestamp("2024-01-01"))) == 5


def test_station_and_site_groups(table: pd.DataFrame) -> None:
    assert group_sizes(station_groups(table)).tolist() == [2, 2, 1, 1, 1, 1]
    assert group_sizes(site_groups(table, decimals=3)).tolist() == [2, 2, 1, 2, 2, 1]


def test_twin_counts_and_agreement(table: pd.DataFrame) -> None:
    groups = site_groups(table, decimals=3)
    counts = twin_counts(groups, table["label"], CLASS_NAMES)
    assert counts.loc["good", "with a twin"] == 3 and counts.loc["bad", "with a twin"] == 1
    assert label_agreement(groups, table["label"]).to_dict() == {"all good": 1, "mixed": 1}


def test_twin_log_ratios(table: pd.DataFrame) -> None:
    ratios = twin_log_ratios(site_groups(table, decimals=3), table["rotd50_pga"])
    np.testing.assert_allclose(sorted(ratios), [np.log10(1.1), 1.0])


def test_twins_in_training_shares() -> None:
    groups = pd.Series([f"g{index // 2}" for index in range(40)])
    labels = pd.Series([index // 2 % 2 for index in range(40)])
    shares = twins_in_training_shares(groups, labels, per_class=None, n_folds=5, seed=0, class_names=CLASS_NAMES)
    assert len(shares) == 10 and shares["test records"].sum() == 40
    assert (shares["share with a same-label twin in training"] <= shares["share with a twin in training"]).all()
    with pytest.raises(ValueError):
        twins_in_training_shares(groups, labels, per_class=100, n_folds=5, seed=0, class_names=CLASS_NAMES)


def test_labels_for_records() -> None:
    from wqu.data.esm_flatfile import labels_for_records

    flatfile = pd.DataFrame({"esm_event_id": ["E1", "E1", "E2", "E2"], "network_code": ["IT"] * 4,
                             "station_code": ["A", "B", "C", "C"], "location_code": ["", "", "", ""],
                             "channel_code": ["HN"] * 4, "processing_status": ["processed", "discarded", "processed",
                                                                               "processed"]})
    records = pd.DataFrame({"event": ["E1", "E1", "E2", "E9"], "network": ["IT"] * 4, "station": ["A", "B", "C", "A"],
                            "location": [np.nan] * 4, "channel": ["HN"] * 4}, index=[10, 11, 12, 13])
    labels = labels_for_records(records, ("event", "network", "station", "location", "channel"), flatfile)
    assert labels.loc[10] == 0 and labels.loc[11] == 1
    assert pd.isna(labels.loc[12]) and pd.isna(labels.loc[13])
