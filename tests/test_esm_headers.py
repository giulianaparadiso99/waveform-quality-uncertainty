from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from wqu.data.esm_headers import (
    CHANNEL_COLUMN,
    END_COLUMN,
    MISSING_STATUS,
    NO_TRACE_STATUS,
    READ_STATUS,
    RECORD_COLUMN,
    START_COLUMN,
    STATUS_COLUMN,
    TIME_STAMP_COLUMN,
    record_components,
    scan_components,
)


def write_file(path: Path, with_traces: bool = True) -> Path:
    """Small ASDF-like file with two converted components and one processed component."""
    with h5py.File(path, "w") as file:
        waveforms = file.create_group("Waveforms/AC.FIER")
        headers = file.create_group("AuxiliaryData/Headers/AC_FIER")
        if with_traces:
            for channel, start, stamp in (("HNE", "2014-01-20T14:40:36", "20200906_152413.396"),
                                          ("HNN", "2014-01-20T14:40:30", "20230102_101010.000")):
                name = f"AC.FIER.00.{channel}__{start}__2014-01-20T14:42:13__00_{channel.lower()}_al_2014_0005"
                waveforms.create_dataset(name + "_acc_cv", data=np.zeros(3))
                waveforms.create_dataset(name + "_acc_mp", data=np.zeros(3))
                headers.create_dataset(f"00_{channel.lower()}_al_2014_0005_acc_cv", data=np.zeros(0))
                headers[f"00_{channel.lower()}_al_2014_0005_acc_cv"].attrs["time_stamp"] = stamp
    return path


def test_record_components_reads_windows_and_time_stamps_of_converted_traces(tmp_path: Path):
    rows = record_components(write_file(tmp_path / "record.h5"))
    assert [row[CHANNEL_COLUMN] for row in rows] == ["HNE", "HNN"]
    assert rows[0][START_COLUMN] == "2014-01-20T14:40:36"
    assert rows[1]["cv_time_stamp"] == "20230102_101010.000"
    assert {row[STATUS_COLUMN] for row in rows} == {READ_STATUS}


def test_record_components_reports_missing_and_empty_files(tmp_path: Path):
    assert record_components(tmp_path / "absent.h5")[0][STATUS_COLUMN] == MISSING_STATUS
    empty = write_file(tmp_path / "empty.h5", with_traces=False)
    assert record_components(empty)[0][STATUS_COLUMN] == NO_TRACE_STATUS


def test_scan_components_returns_one_row_per_component_with_parsed_times(tmp_path: Path):
    paths = pd.Series({"rec0": str(write_file(tmp_path / "a.h5")), "rec1": str(tmp_path / "absent.h5")})
    table = scan_components(paths)
    assert list(table[RECORD_COLUMN]) == ["rec0", "rec0", "rec1"]
    assert table.loc[0, TIME_STAMP_COLUMN] == pd.Timestamp("2020-09-06 15:24:13.396")
    assert table.loc[1, END_COLUMN] == pd.Timestamp("2014-01-20 14:42:13")
    assert pd.isna(table.loc[2, START_COLUMN])
