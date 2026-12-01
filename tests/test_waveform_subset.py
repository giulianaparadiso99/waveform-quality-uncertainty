"""Tests of the writing of a waveform subset in the format of the development subset."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from wqu.config import load_config
from wqu.data.remote import DEV_INDEX_COLUMN, WAVEFORM_DATASET, load_dev_subset_records
from wqu.data.waveforms import (
    RECORD_COLUMN,
    SAMPLING_RATE_ATTRIBUTE,
    STORED_SAMPLING_RATE_COLUMN,
    iter_waveform_batches,
    write_waveform_subset,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
N_RECORDS = 12
RATE_HZ = 200.0
SEED = 0


@pytest.fixture()
def source(tmp_path: Path):
    """Configuration reading a synthetic development subset, and its records."""
    config = load_config(CONFIG_PATH)
    n_samples = int(round(config.data.waveform_length_s * RATE_HZ))
    traces = np.random.default_rng(SEED).standard_normal((N_RECORDS, 3, n_samples)).astype(np.float32)
    with h5py.File(tmp_path / "source.h5", mode="w") as output:
        output.create_dataset(WAVEFORM_DATASET, data=traces)
    records = pd.DataFrame({STORED_SAMPLING_RATE_COLUMN: RATE_HZ, config.columns.label: np.arange(N_RECORDS) % 2,
                            DEV_INDEX_COLUMN: np.arange(N_RECORDS)}, index=np.arange(100, 100 + N_RECORDS))
    config = replace(config, waveforms=replace(config.waveforms, source="dev_subset",
                                               dev_subset_file=tmp_path / "source.h5"))
    return config, records, traces


def test_write_and_read_back(source, tmp_path: Path) -> None:
    config, records, traces = source
    chosen = records.iloc[[7, 2, 9]]
    table = write_waveform_subset(chosen, config, tmp_path / "subset.h5",
                                  tmp_path / "subset.csv")
    assert table[DEV_INDEX_COLUMN].tolist() == [0, 1, 2]
    with h5py.File(tmp_path / "subset.h5", mode="r") as stored:
        assert stored.attrs[SAMPLING_RATE_ATTRIBUTE] == RATE_HZ
        np.testing.assert_array_equal(stored[WAVEFORM_DATASET][()], traces[[7, 2, 9]])
    written = load_dev_subset_records(tmp_path / "subset.csv")
    assert written[RECORD_COLUMN].tolist() == chosen.index.tolist()
    reader = replace(config, waveforms=replace(config.waveforms, dev_subset_file=tmp_path / "subset.h5"))
    read_back = np.concatenate([batch_traces for _, batch_traces in iter_waveform_batches(written, reader)])
    np.testing.assert_array_equal(read_back, traces[[7, 2, 9]])


def test_refuses_existing_file(source, tmp_path: Path) -> None:
    config, records, _ = source
    (tmp_path / "subset.h5").touch()
    with pytest.raises(FileExistsError):
        write_waveform_subset(records, config, tmp_path / "subset.h5",
                              tmp_path / "subset.csv")
