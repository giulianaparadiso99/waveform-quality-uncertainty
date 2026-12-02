"""Tests of the predictions per record of the runs of Shalabi et al."""

import pandas as pd
import pytest

from wqu.evaluation.shalabi_predictions import check_against_results, fold_accuracies, record_of_sample


def test_record_of_sample() -> None:
    assert record_of_sample({"HNE": "/data/esm_original/BadQuality/BQ_HNE_84627.png"}) == 84627


def test_fold_accuracies_and_check() -> None:
    predictions = pd.DataFrame({"fold": [1, 1, 2, 2], "label": [1, 0, 1, 0], "probability": [0.9, 0.6, 0.2, 0.1]})
    accuracies = fold_accuracies(predictions)
    assert accuracies.to_dict() == {1: 0.5, 2: 0.5}
    check_against_results(predictions, pd.DataFrame({"test_accuracy": [0.5, 0.5]}))
    with pytest.raises(ValueError):
        check_against_results(predictions, pd.DataFrame({"test_accuracy": [0.5, 1.0]}))
