"""Tests of the download plan of the ESM flatfile and of the parallel download of records."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import io
from pathlib import Path
import threading

import h5py
import numpy as np
import pandas as pd
import pytest

from wqu.data.esm_bulk_download import (
    DOWNLOAD_POSITION_COLUMN,
    KEY_ROWS_COLUMN,
    LABEL_COLUMN,
    LABELS_AGREE_COLUMN,
    RELATIVE_PATH_COLUMN,
    download_plan,
    latest_outcomes,
    records_to_request,
)
from wqu.data.esm_eventdata import INVALID_STATUS_PREFIX, STATUS_COLUMN, download_to_paths

GOOD_STATION = "GOOD"


def flatfile() -> pd.DataFrame:
    """Five rows: two good, two bad with the same key, one without label."""
    return pd.DataFrame({
        "esm_event_id": ["EV-1", "EV-2", "EV-3", "EV-3", "EV-4"],
        "network_code": ["IT", "IT", "IV", "IV", "IT"],
        "station_code": ["AAA", "BBB", "CCC", "CCC", "DDD"],
        "location_code": ["00", None, "", "", "00"],
        "channel_code": ["HN", "HG", "HN", "HN", "HN"],
        "event_time": ["2010-01-02T03:04:05", "2011-05-06T00:00:00", "2012-07-08T00:00:00", "2012-07-08T00:00:00",
                       None],
        "processing_status": ["processed", "processed", "discarded", "discarded", "unprocessed"],
    })


def test_plan_puts_bad_records_first_and_keeps_one_row_per_key():
    plan = download_plan(flatfile())
    assert list(plan[LABEL_COLUMN]) == [1, 0, 0]
    assert list(plan[DOWNLOAD_POSITION_COLUMN]) == [0, 1, 2]
    assert plan.iloc[0][KEY_ROWS_COLUMN] == 2 and bool(plan.iloc[0][LABELS_AGREE_COLUMN])
    assert list(plan.index) == ["EV-3_IV_CCC__HN", "EV-1_IT_AAA_00_HN", "EV-2_IT_BBB__HG"]
    assert plan.loc["EV-1_IT_AAA_00_HN", RELATIVE_PATH_COLUMN] == "2010/EV-1_IT_AAA_00_HN.h5"


def test_plan_keeps_only_the_channels_asked():
    assert list(download_plan(flatfile(), channels=["HN"]).index) == ["EV-3_IV_CCC__HN", "EV-1_IT_AAA_00_HN"]


def test_records_without_data_are_not_requested_again(tmp_path: Path):
    plan = download_plan(flatfile())
    outcomes_path = tmp_path / "downloads.csv"
    pd.DataFrame({STATUS_COLUMN: ["ok", f"{INVALID_STATUS_PREFIX}: empty response"]},
                 index=pd.Index(plan.index[:2], name="record")).to_csv(outcomes_path)
    previous = latest_outcomes(outcomes_path)
    assert list(records_to_request(plan, previous, retry_invalid=False)) == [plan.index[0], plan.index[2]]
    assert list(records_to_request(plan, previous, retry_invalid=True)) == list(plan.index)


@pytest.fixture
def service():
    """Local service answering with an HDF5 file for the station GOOD and an empty response otherwise."""
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file["data"] = np.arange(3)
    content = buffer.getvalue()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = content if f"station={GOOD_STATION}" in self.path else b""
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *arguments):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/query"
    server.shutdown()


def test_parallel_download_keeps_the_order_and_skips_valid_files(service: str, tmp_path: Path):
    stations = [GOOD_STATION, "EMPTY", GOOD_STATION, GOOD_STATION]
    index = pd.Index([f"r{position}" for position in range(len(stations))])
    urls = pd.Series([f"{service}?station={station}&n={position}" for position, station in enumerate(stations)],
                     index=index)
    paths = pd.Series([tmp_path / "2010" / f"{record}.h5" for record in index], index=index)
    first = download_to_paths(urls, paths, timeout_s=5, method="POST", retries=0, workers=3)
    assert list(first.index) == list(index)
    assert list(first[STATUS_COLUMN].str.split(":").str[0]) == ["ok", "failed", "ok", "ok"]
    second = download_to_paths(urls, paths, timeout_s=5, method="POST", retries=0, workers=3)
    assert list(second[STATUS_COLUMN].str.split(":").str[0]) == ["cached", "failed", "cached", "cached"]
