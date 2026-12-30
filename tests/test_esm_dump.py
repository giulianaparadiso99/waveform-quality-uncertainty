"""Tests of the matching of downloaded records with the ESM 2.0 metadata dump."""

from pathlib import Path

import pandas as pd
import pytest

from wqu.data.esm_bulk_download import EVENT_TIME_COLUMN, LABEL_COLUMN
from wqu.data.esm_dump import day_after_last_event, dump_labels, dump_pool, read_dump_records

DUMP_HEADER = "net_code;station_code;location_code;itaca_event_id;instrument_code;epi_dist;processed_code"


def write_dump(path: Path, rows: list[str]) -> Path:
    """waveform.csv with a few columns of the dump."""
    path.write_text("\n".join([DUMP_HEADER, *rows]) + "\n")
    return path


def plan_rows(rows: list[tuple[str, str, str, str, int, str]]) -> pd.DataFrame:
    """Plan rows: (event, network, station, location, current label, event time), all HN."""
    return pd.DataFrame({
        "esm_event_id": [row[0] for row in rows], "network_code": [row[1] for row in rows],
        "station_code": [row[2] for row in rows], "location_code": [row[3] for row in rows],
        "channel_code": "HN", LABEL_COLUMN: [row[4] for row in rows], EVENT_TIME_COLUMN: [row[5] for row in rows],
    }, index=pd.Index([f"rec{position}" for position in range(len(rows))], name="record"))


def test_read_dump_records_keeps_good_and_bad_records(tmp_path: Path):
    dump = read_dump_records(write_dump(tmp_path / "waveform.csv", [
        "IT;AAA;;E1;HN;10.0;1", "IT;BBB;00;E1;HN;12.0;9", "IT;CCC;;E1;HN;15.0;8"]))
    assert list(dump["station_code"]) == ["AAA", "BBB"]
    assert list(dump["dump_label"]) == [0, 1]
    assert dump.loc[1, "location_code"] == "00"


def test_read_dump_records_reports_a_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        read_dump_records(tmp_path / "waveform.csv")


def test_dump_labels_match_exactly_then_without_the_location(tmp_path: Path):
    dump = read_dump_records(write_dump(tmp_path / "waveform.csv", [
        "IT;AAA;;E1;HN;1;9",     # exact match of rec0, label changed since 2022
        "HI;KRK1;00;E2;HN;1;1",  # location changed: unique, matched without it (rec1)
        "IT;DDD;00;E3;HN;1;1",   # rec3 and rec4 share the key without location: ambiguous, not matched
        "IT;EEE;;E4;HN;1;9",     # not in the plan
    ]))
    plan = plan_rows([("E1", "IT", "AAA", "", 0, "2010-01-01"), ("E2", "HI", "KRK1", "", 0, "2011-01-01"),
                      ("E9", "IT", "ZZZ", "", 1, "2012-01-01"), ("E3", "IT", "DDD", "", 0, "2013-01-01"),
                      ("E3", "IT", "DDD", "01", 0, "2013-01-01")])
    labels = dump_labels(plan, dump)
    assert labels.to_dict() == {"rec0": 1, "rec1": 0}
    pool = dump_pool(plan, dump)
    assert list(pool.index) == ["rec0", "rec1"]
    assert list(pool[LABEL_COLUMN]) == [1, 0]
    assert list(pool[f"{LABEL_COLUMN}_now"]) == [0, 0]


def test_day_after_last_event():
    plan = plan_rows([("E1", "IT", "AAA", "", 0, "2021-06-16T23:10:00"), ("E2", "IT", "BBB", "", 1, "2015-01-01")])
    assert day_after_last_event(plan) == "2021-06-17"
