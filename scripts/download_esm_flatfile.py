"""Download every record of the ESM flatfile used by Shalabi et al. (2026) from the ESM event-data service.

The plan (``wqu.data.esm_bulk_download``) lists the records of the flatfile in their download order: first the
bad records, then the good ones, each class in flatfile order. It is written once to ``<output dir>/records.csv``
and reused when the script is started again. The files go to ``<output dir>/waveforms/<year>/<record>.h5`` and the
outcome of every request is appended to ``<output dir>/downloads.csv`` after each block of records, so the script
can be stopped at any time (Ctrl+C) and started again with the same command: it continues where it stopped.

Example, from the repository root, keeping the Mac awake while it runs:

    caffeinate -i python scripts/download_esm_flatfile.py \\
        --flatfile data/esm_flatfile/flatfile_shalabi_query.csv \\
        --output-dir "/Volumes/SSD 1TB/esm_flatfile_download" --workers 3
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import shutil

import pandas as pd

from wqu.data.esm_bulk_download import (
    LABEL_COLUMN,
    RELATIVE_PATH_COLUMN,
    TIME_COLUMN,
    URL_COLUMN,
    download_plan,
    latest_outcomes,
    outcome_counts,
    read_plan,
    records_to_request,
)
from wqu.data.esm_eventdata import download_to_paths
from wqu.data.esm_flatfile import read_flatfile

PLAN_FILE = "records.csv"
OUTCOMES_FILE = "downloads.csv"
WAVEFORMS_FOLDER = "waveforms"
CLASS_NAMES = {0: "good", 1: "bad"}
DOWNLOAD_METHOD = "POST"
# Size and duration of a record measured in notebook 20, for the estimates printed before the download.
MEGABYTES_PER_RECORD = 0.75
SECONDS_PER_REQUEST = 2.0
SECONDS_PER_HOUR = 3600.0


def parse_arguments() -> argparse.Namespace:
    """Command-line arguments of the script."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--flatfile", type=Path, required=True, help="CSV of the flatfile (separator ';').")
    parser.add_argument("--output-dir", type=Path, required=True, help="Folder of the plan, outcomes and files.")
    parser.add_argument("--workers", type=int, default=3, help="Requests sent at the same time.")
    parser.add_argument("--timeout", type=float, default=120.0, help="Timeout of each request, s.")
    parser.add_argument("--retries", type=int, default=3, help="New attempts after a network error or timeout.")
    parser.add_argument("--block-records", type=int, default=500,
                        help="Records per block (the outcomes are saved after each block).")
    parser.add_argument("--channels", nargs="+", default=None, help="Band and instrument codes kept, e.g. HN.")
    parser.add_argument("--limit", type=int, default=None, help="Request only the first records of the plan.")
    parser.add_argument("--retry-invalid", action="store_true",
                        help="Request again the records whose response was not an HDF5 file.")
    parser.add_argument("--min-free-gb", type=float, default=5.0, help="Stop when less free space is left, GB.")
    return parser.parse_args()


def saved_plan(flatfile_path: Path, plan_path: Path, channels: list[str] | None) -> pd.DataFrame:
    """The download plan: computed and written on the first run, read and checked on the next ones.

    Args:
        flatfile_path: CSV of the flatfile.
        plan_path: File of the plan.
        channels: Band and instrument codes kept, or None for all.

    Returns:
        The plan.

    Raises:
        ValueError: If a saved plan differs from the one computed from the flatfile and the channels.
    """
    plan = download_plan(read_flatfile(flatfile_path), channels)
    if plan_path.is_file():
        if not read_plan(plan_path).index.equals(plan.index):
            raise ValueError(f"{plan_path} holds another plan (other flatfile or channels): use another output "
                             "folder or delete it.")
        return plan
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan.to_csv(plan_path)
    return plan


def print_plan_summary(plan: pd.DataFrame, requested: pd.Index, workers: int) -> None:
    """Records per class and estimates of size and duration of the requests of this run."""
    counts = plan[LABEL_COLUMN].map(CLASS_NAMES).value_counts().to_dict()
    print(f"Plan: {len(plan):,} records {counts}; to request in this run: {len(requested):,} "
          "(records with a valid file are skipped quickly)")
    print(f"At most about {len(requested) * MEGABYTES_PER_RECORD / 1e3:.0f} GB and "
          f"{len(requested) * SECONDS_PER_REQUEST / workers / SECONDS_PER_HOUR:.0f} hours with {workers} workers")


def append_outcomes(outcomes: pd.DataFrame, path: Path) -> None:
    """Append the outcomes of a block to the table of outcomes, with the time they were saved."""
    stamped = outcomes.assign(**{TIME_COLUMN: datetime.now().isoformat(timespec="seconds")})
    stamped.to_csv(path, mode="a", header=not path.is_file())


def free_gigabytes(folder: Path) -> float:
    """Free space on the disk of a folder, GB."""
    return shutil.disk_usage(folder).free / 1e9


def main() -> None:
    """Download the records of the plan block by block, saving the outcomes after each block."""
    arguments = parse_arguments()
    if arguments.block_records < 1:
        raise ValueError("--block-records must be positive.")
    plan_path = arguments.output_dir / PLAN_FILE
    outcomes_path = arguments.output_dir / OUTCOMES_FILE
    waveforms_dir = arguments.output_dir / WAVEFORMS_FOLDER
    plan = saved_plan(arguments.flatfile, plan_path, arguments.channels)
    requested = records_to_request(plan, latest_outcomes(outcomes_path), arguments.retry_invalid)
    if arguments.limit is not None:
        requested = requested[:arguments.limit]
    print_plan_summary(plan, requested, arguments.workers)
    for start in range(0, len(requested), arguments.block_records):
        if free_gigabytes(arguments.output_dir) < arguments.min_free_gb:
            print(f"Stopped: less than {arguments.min_free_gb} GB free on {arguments.output_dir}.")
            break
        block = plan.loc[requested[start:start + arguments.block_records]]
        paths = block[RELATIVE_PATH_COLUMN].map(lambda relative: waveforms_dir / relative)
        outcomes = download_to_paths(block[URL_COLUMN], paths, timeout_s=arguments.timeout, method=DOWNLOAD_METHOD,
                                     retries=arguments.retries, workers=arguments.workers)
        append_outcomes(outcomes, outcomes_path)
        print(f"Records {start + 1:,}-{start + len(block):,} of {len(requested):,}: {outcome_counts(outcomes)}")
    print(f"Outcome of every record so far: {outcome_counts(latest_outcomes(outcomes_path))}")


if __name__ == "__main__":
    main()
