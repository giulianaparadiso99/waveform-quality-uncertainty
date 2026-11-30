"""Tests of the write order of the feature files and of the repair of rows never written."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from wqu.config import OBSPY_REPRESENTATION
from wqu.preprocessing.obspy_features import HAS_DATA_DATASET, unwritten_obspy_rows
from wqu.preprocessing.pipeline import (
    PROCESSED_DATASET,
    REPRESENTATIONS,
    all_zero_rows,
    mark_processed,
    partial_path,
    reopen_feature_file,
    reopen_unwritten_rows,
    unwritten_feature_rows,
)

N_RECORDS = 10
IMAGE_SHAPE = (3, 4, 5)
LOST_ROWS = np.array([3, 4, 5])
EMPTY_ROW = 8
SMALL_BLOCK = 4


def _decibel_file(path: Path) -> Path:
    """Feature file of the 02b layout, complete, with the rows ``LOST_ROWS`` never written."""
    with h5py.File(path, mode="w") as output:
        for name in REPRESENTATIONS:
            values = np.full((N_RECORDS, *IMAGE_SHAPE), -40.0, dtype="float16")
            values[LOST_ROWS] = 0.0
            output.create_dataset(name, data=values, chunks=(1, *IMAGE_SHAPE))
        output.create_dataset(PROCESSED_DATASET, data=np.ones(N_RECORDS, dtype=bool))
    return path


def _obspy_file(path: Path) -> Path:
    """Feature file of the 02d layout: rows ``LOST_ROWS`` lost, row ``EMPTY_ROW`` without data (zeros on purpose)."""
    images = np.full((N_RECORDS, *IMAGE_SHAPE), 0.3, dtype="float16")
    images[LOST_ROWS] = 0.0
    images[EMPTY_ROW] = 0.0
    has_data = np.ones((N_RECORDS, IMAGE_SHAPE[0]), dtype=bool)
    has_data[EMPTY_ROW] = False
    with h5py.File(path, mode="w") as output:
        output.create_dataset(OBSPY_REPRESENTATION, data=images, chunks=(1, *IMAGE_SHAPE))
        output.create_dataset(HAS_DATA_DATASET, data=has_data)
        output.create_dataset(PROCESSED_DATASET, data=np.ones(N_RECORDS, dtype=bool))
    return path


def test_all_zero_rows_across_blocks(tmp_path: Path) -> None:
    path = _decibel_file(tmp_path / "features.h5")
    np.testing.assert_array_equal(all_zero_rows(path, REPRESENTATIONS[0], SMALL_BLOCK), LOST_ROWS)


def test_all_zero_rows_unknown_dataset(tmp_path: Path) -> None:
    path = _decibel_file(tmp_path / "features.h5")
    with pytest.raises(KeyError):
        all_zero_rows(path, "missing")


def test_unwritten_feature_rows(tmp_path: Path) -> None:
    path = _decibel_file(tmp_path / "features.h5")
    np.testing.assert_array_equal(unwritten_feature_rows(path), LOST_ROWS)


def test_unwritten_obspy_rows_skip_records_without_data(tmp_path: Path) -> None:
    path = _obspy_file(tmp_path / "features.h5")
    np.testing.assert_array_equal(unwritten_obspy_rows(path, SMALL_BLOCK), LOST_ROWS)


def test_mark_processed_sets_only_given_rows(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "flags.h5", mode="w") as output:
        output.create_dataset(PROCESSED_DATASET, data=np.zeros(N_RECORDS, dtype=bool))
        mark_processed(output, [7, 2])
        mark_processed(output, [])
        flags = output[PROCESSED_DATASET][()]
    np.testing.assert_array_equal(np.flatnonzero(flags), [2, 7])


def test_reopen_feature_file(tmp_path: Path) -> None:
    path = _decibel_file(tmp_path / "features.h5")
    temporary = reopen_feature_file(path, LOST_ROWS)
    assert temporary == partial_path(path) and temporary.exists() and not path.exists()
    with h5py.File(temporary, mode="r") as stored:
        np.testing.assert_array_equal(np.flatnonzero(~stored[PROCESSED_DATASET][()]), LOST_ROWS)


def test_reopen_feature_file_refuses_existing_partial(tmp_path: Path) -> None:
    path = _decibel_file(tmp_path / "features.h5")
    partial_path(path).touch()
    with pytest.raises(FileExistsError):
        reopen_feature_file(path, LOST_ROWS)


def test_reopen_feature_file_rows_outside(tmp_path: Path) -> None:
    path = _decibel_file(tmp_path / "features.h5")
    with pytest.raises(IndexError):
        reopen_feature_file(path, np.array([N_RECORDS]))


def test_reopen_unwritten_rows(tmp_path: Path) -> None:
    missing = tmp_path / "missing.h5"
    assert len(reopen_unwritten_rows(missing, unwritten_feature_rows)) == 0
    path = _obspy_file(tmp_path / "features.h5")
    np.testing.assert_array_equal(reopen_unwritten_rows(path, unwritten_obspy_rows), LOST_ROWS)
    assert partial_path(path).exists()
