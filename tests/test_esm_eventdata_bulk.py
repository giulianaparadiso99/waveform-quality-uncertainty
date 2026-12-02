"""Tests of the bulk download of ESM event data and of the images drawn from the downloaded traces."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyasdf
import pytest
from obspy import Stream, Trace, UTCDateTime

import wqu.data.esm_eventdata as esm_eventdata
from wqu.config import load_config
from wqu.data.esm_eventdata import (
    CACHED_STATUS,
    DOWNLOADED_STATUS,
    FAILED_STATUS_PREFIX,
    INVALID_STATUS_PREFIX,
    download_records,
    eventdata_path,
    store_eventdata_chain_outputs,
)
from wqu.preprocessing.staged_figures import crop, figure_data_box, grey, read_stage_images, resize

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
KEY_COLUMNS = ("event", "network", "station", "location", "channel")
ORIENTATION_COLUMNS = ("orientation_u", "orientation_v", "orientation_w")
COMPONENTS = ("u", "v", "w")
RATE_HZ = 100.0
DURATION_S = 30
SEED = 0


def _records(indices: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"event": "EV", "network": "IT", "station": "ABC", "location": np.nan, "channel": "HN",
                         "orientation_u": "E", "orientation_v": "N", "orientation_w": "Z", "label": 0},
                        index=indices)


def _write_asdf(path: Path, channels: tuple[str, ...]) -> None:
    """ASDF file with one station and one waveform tag per channel, as the event-data service returns."""
    rng = np.random.default_rng(SEED)
    with pyasdf.ASDFDataSet(str(path), mode="w") as dataset:
        for channel in channels:
            trace = Trace(rng.standard_normal(int(RATE_HZ * DURATION_S)),
                          header={"network": "IT", "station": "ABC", "channel": channel,
                                  "sampling_rate": RATE_HZ, "starttime": UTCDateTime(2020, 1, 1)})
            dataset.add_waveforms(Stream([trace]), tag=f"{channel.lower()}_cv")


def test_download_records_retries_and_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"count": 0}

    def flaky_download(url: str, path: Path, **_: object) -> Path:
        calls["count"] += 1
        if calls["count"] == 1:
            raise TimeoutError("timed out")
        with h5py.File(path, mode="w") as output:
            output.attrs["file_format"] = "ASDF"
        return path

    monkeypatch.setattr(esm_eventdata, "download_file", flaky_download)
    first = download_records(_records([1]), KEY_COLUMNS, tmp_path, timeout_s=1.0, method="POST", retry_wait_s=0.0)
    assert first.loc[1, "status"] == DOWNLOADED_STATUS and first.loc[1, "attempts"] == 2
    again = download_records(_records([1]), KEY_COLUMNS, tmp_path, timeout_s=1.0, method="POST", retry_wait_s=0.0)
    assert again.loc[1, "status"] == CACHED_STATUS


def test_download_records_reports_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_download(url: str, path: Path, **_: object) -> Path:
        raise ConnectionResetError("reset")

    monkeypatch.setattr(esm_eventdata, "download_file", failing_download)
    table = download_records(_records([2]), KEY_COLUMNS, tmp_path, timeout_s=1.0, method="POST", retries=1,
                             retry_wait_s=0.0)
    assert table.loc[2, "status"].startswith(FAILED_STATUS_PREFIX) and table.loc[2, "attempts"] == 2
    assert not eventdata_path(tmp_path, 2).exists()


def test_download_records_rejects_text_responses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def text_response(url: str, path: Path, **_: object) -> Path:
        path.write_text("No data found for the requested record")
        return path

    eventdata_path(tmp_path, 4).write_text("left by an earlier run")
    monkeypatch.setattr(esm_eventdata, "download_file", text_response)
    table = download_records(_records([4]), KEY_COLUMNS, tmp_path, timeout_s=1.0, method="POST", retry_wait_s=0.0)
    assert table.loc[4, "status"].startswith(INVALID_STATUS_PREFIX)
    assert "No data found" in table.loc[4, "status"] and table.loc[4, "attempts"] == 1
    assert not eventdata_path(tmp_path, 4).exists()


def test_chain_from_downloaded_records(tmp_path: Path) -> None:
    settings = replace(load_config(CONFIG_PATH).preprocessing.obspy_spectrogram, rendering="figure", workers=1)
    _write_asdf(eventdata_path(tmp_path, 5), ("HNE", "HNN", "HNZ"))
    _write_asdf(eventdata_path(tmp_path, 6), ("HNE", "HNN"))
    steps = (crop(figure_data_box(settings)), grey(), resize(64, 64, "bilinear"))
    folder, suffix, table = store_eventdata_chain_outputs(_records([5, 6]), tmp_path, settings, tmp_path / "stages",
                                                          COMPONENTS, ORIENTATION_COLUMNS, steps, 2)
    assert table.loc[5, "figure_sampling_rate_hz"] == RATE_HZ
    assert table.loc[5].filter(like="has_figure").astype(bool).all()
    assert not table.loc[6, "has_figure_w"]
    images = read_stage_images(folder, suffix, table, COMPONENTS, 0.0)
    assert images.shape == (2, 3, 64, 64) and (images[1, 2] == 0.0).all()


def test_chain_refuses_missing_downloads(tmp_path: Path) -> None:
    settings = load_config(CONFIG_PATH).preprocessing.obspy_spectrogram
    with pytest.raises(FileNotFoundError):
        store_eventdata_chain_outputs(_records([9]), tmp_path, settings, tmp_path / "stages", COMPONENTS,
                                      ORIENTATION_COLUMNS, (grey(),), None)
