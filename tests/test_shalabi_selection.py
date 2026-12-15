"""Tests of the selection of downloaded ESM records as in Shalabi et al."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from wqu.data.esm_bulk_download import (
    CHANNEL_COLUMN,
    DOWNLOAD_POSITION_COLUMN,
    EVENT_TIME_COLUMN,
    LABEL_COLUMN,
    RELATIVE_PATH_COLUMN,
)
from wqu.data.esm_eventdata import STATUS_COLUMN
from wqu.data.shalabi_selection import (
    COMPLETE_COLUMN,
    PATH_COLUMN,
    complete_in_order,
    downloaded_pool,
    file_channels,
    ordered_complete_selection,
    selection_table,
)


def write_asdf_like(path: Path, channels: list[str]) -> None:
    """HDF5 file with the waveform names of an ASDF file of one station."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        station = file.create_group("Waveforms").create_group("IT.AAA")
        station.create_dataset("StationXML", data=np.zeros(1))
        for channel in channels:
            station.create_dataset(f"IT.AAA..{channel}__2016-01-01T00:00:00__2016-01-01T00:01:00__cv", data=np.zeros(4))


def plan_and_files(tmp_path: Path) -> pd.DataFrame:
    """Six records: bad first; the second bad and the first good lack HNZ; the last record is after 2023."""
    complete = ["HNE", "HNN", "HNZ"]
    rows = [(1, complete, "2010"), (1, ["HNE", "HNN"], "2011"), (1, complete, "2012"),
            (0, ["HNE", "HNN"], "2010"), (0, complete, "2011"), (0, complete, "2024")]
    names = [f"rec{position}" for position in range(len(rows))]
    for name, (_, channels, year) in zip(names, rows):
        write_asdf_like(tmp_path / year / f"{name}.h5", channels)
    return pd.DataFrame({
        LABEL_COLUMN: [row[0] for row in rows],
        CHANNEL_COLUMN: "HN",
        EVENT_TIME_COLUMN: [f"{row[2]}-06-01T00:00:00" for row in rows],
        DOWNLOAD_POSITION_COLUMN: range(len(rows)),
        RELATIVE_PATH_COLUMN: [f"{row[2]}/{name}.h5" for name, row in zip(names, rows)],
    }, index=pd.Index(names, name="record"))


def test_file_channels_reads_the_waveform_names(tmp_path: Path):
    write_asdf_like(tmp_path / "a.h5", ["HNZ", "HNE", "HNN"])
    assert file_channels(tmp_path / "a.h5") == ("HNE", "HNN", "HNZ")


def test_selection_takes_the_first_complete_records_before_2024(tmp_path: Path):
    plan = plan_and_files(tmp_path)
    outcomes = pd.DataFrame({STATUS_COLUMN: "ok"}, index=plan.index)
    pool = downloaded_pool(plan, outcomes, "HN", "2024-01-01")
    assert list(pool.index) == ["rec0", "rec1", "rec2", "rec3", "rec4"]
    scan_path = tmp_path / "scan.csv"
    scan = complete_in_order(pool, tmp_path, {1: 2, 0: 1}, scan_path, block_records=1)
    assert not scan.loc["rec1", COMPLETE_COLUMN]
    selected = ordered_complete_selection(pool, scan, {1: 2, 0: 1})
    assert list(selected.index) == ["rec0", "rec2", "rec4"]
    again = complete_in_order(pool, tmp_path, {1: 2, 0: 1}, scan_path, block_records=1)
    assert again.sort_index().equals(scan.sort_index())
    table = selection_table(selected, tmp_path)
    assert list(table.index) == [0, 2, 4]
    assert table.loc[4, PATH_COLUMN] == str(tmp_path / "2011" / "rec4.h5")
