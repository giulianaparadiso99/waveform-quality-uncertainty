"""Tests of the extension of a selection of records to a larger nested one."""

import numpy as np
import pandas as pd
import pytest

from wqu.data.sampling import extend_per_label

SEED = 0


def pool(records_per_label: int) -> pd.Series:
    """Labels 0 and 1 alternating over ``2 * records_per_label`` records indexed from 100."""
    return pd.Series(np.arange(2 * records_per_label) % 2, index=np.arange(100, 100 + 2 * records_per_label))


def test_extension_keeps_the_selection_and_balances_labels():
    labels = pool(50)
    kept = pd.Index([100, 101, 102, 103])
    extended = extend_per_label(labels, kept, 10, SEED)
    assert list(extended[:len(kept)]) == list(kept)
    assert extended.is_unique
    assert labels.loc[extended].value_counts().to_dict() == {0: 10, 1: 10}


def test_extension_is_reproducible():
    labels = pool(50)
    kept = pd.Index([100, 101])
    assert extend_per_label(labels, kept, 10, SEED).equals(extend_per_label(labels, kept, 10, SEED))


def test_short_pool_is_refused():
    with pytest.raises(ValueError, match="left in the pool"):
        extend_per_label(pool(5), pd.Index([100, 101]), 10, SEED)


def test_selection_outside_the_pool_is_refused():
    with pytest.raises(ValueError, match="not in the pool"):
        extend_per_label(pool(5), pd.Index([1]), 3, SEED)
