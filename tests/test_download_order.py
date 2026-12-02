"""Tests of the selections in the order of the flatfile and of the class differences."""

import numpy as np
import pandas as pd
import pytest

from wqu.data.download_order import (
    cramers_v,
    feature_differences,
    metadata_auc,
    ordered_selection,
    random_selection,
)

SEED = 0
N_RECORDS = 2000


@pytest.fixture()
def table() -> pd.DataFrame:
    """Records in file order: early years first; bad records spread over all the years."""
    rng = np.random.default_rng(SEED)
    year = np.sort(rng.integers(2009, 2024, N_RECORDS))
    label = (rng.random(N_RECORDS) < 0.35).astype(int)
    network = np.where(year < 2016, "OLD", "NEW")
    return pd.DataFrame({"label": label, "year": year, "network": network, "magnitude": rng.normal(4.5, 0.4, N_RECORDS)})


def test_ordered_selection_takes_first_rows(table: pd.DataFrame) -> None:
    bad = int((table["label"] == 1).sum())
    selected = ordered_selection(table, "label", {1: bad, 0: bad})
    good = selected[selected["label"] == 0]
    assert len(good) == bad
    assert good.index.max() == table[table["label"] == 0].index[bad - 1]
    with pytest.raises(ValueError):
        ordered_selection(table, "label", {1: N_RECORDS})


def test_random_selection_sizes(table: pd.DataFrame) -> None:
    selected = random_selection(table, "label", {1: 100, 0: 100}, SEED)
    assert selected["label"].value_counts().to_dict() == {0: 100, 1: 100}


def test_cramers_v_extremes() -> None:
    assert cramers_v(pd.Series(["a"] * 50), pd.Series(["b"] * 50))[0] == pytest.approx(1.0)
    assert cramers_v(pd.Series(["a", "b"] * 50), pd.Series(["a", "b"] * 50))[0] == pytest.approx(0.0)


def test_ordered_selection_separates_classes_more_than_random(table: pd.DataFrame) -> None:
    bad = int((table["label"] == 1).sum())
    ordered = ordered_selection(table, "label", {1: bad, 0: bad})
    randomly = random_selection(table, "label", {1: bad, 0: bad}, SEED)
    ordered_effect = feature_differences(ordered[ordered["label"] == 0], ordered[ordered["label"] == 1],
                                         ["network"], ["year"])
    random_effect = feature_differences(randomly[randomly["label"] == 0], randomly[randomly["label"] == 1],
                                        ["network"], ["year"])
    assert ordered_effect.loc["year", "effect size"] > random_effect.loc["year", "effect size"] + 0.2
    ordered_auc = metadata_auc(ordered, "label", ["network"], ["year", "magnitude"], n_folds=3, seed=SEED).mean()
    random_auc = metadata_auc(randomly, "label", ["network"], ["year", "magnitude"], n_folds=3, seed=SEED).mean()
    assert ordered_auc > random_auc + 0.1
