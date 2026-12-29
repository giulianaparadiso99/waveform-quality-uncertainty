"""Read the windows and update times of the converted traces of the downloaded ESM flatfile.

For every record of the download plan (``records.csv`` of ``scripts/download_esm_flatfile.py``) the downloaded file
is opened and, for each component, the start and end time of the converted trace and the ``time_stamp`` of its
header (last update in ESM) are read (``wqu.data.esm_headers``), without reading the samples. The result is one row
per component, with the label and event time of the record, written to a CSV.

Example, from the repository root:

    python scripts/scan_cv_headers.py \\
        --download-dir "/Volumes/SSD 1TB/esm_flatfile_download" \\
        --output data/esm_flatfile/cv_headers.csv --workers 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

from wqu.data.esm_bulk_download import EVENT_TIME_COLUMN, LABEL_COLUMN, RELATIVE_PATH_COLUMN, read_plan
from wqu.data.esm_headers import READ_STATUS, RECORD_COLUMN, STATUS_COLUMN, scan_components

PLAN_FILE = "records.csv"
WAVEFORMS_FOLDER = "waveforms"


def parse_arguments() -> argparse.Namespace:
    """Command-line arguments of the script."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--download-dir", type=Path, required=True, help="Output folder of the flatfile download.")
    parser.add_argument("--output", type=Path, required=True, help="CSV of the components.")
    parser.add_argument("--workers", type=int, default=4, help="Processes reading the files.")
    parser.add_argument("--limit", type=int, default=None, help="Read only the first records of the plan.")
    return parser.parse_args()


def main() -> None:
    """Scan the downloaded files and write the table of their converted components."""
    arguments = parse_arguments()
    plan_path = arguments.download_dir / PLAN_FILE
    if not plan_path.is_file():
        raise FileNotFoundError(f"{plan_path} not found: check --download-dir (is the external disk connected?).")
    plan = read_plan(plan_path)
    if arguments.limit is not None:
        plan = plan.iloc[:arguments.limit]
    paths = (arguments.download_dir / WAVEFORMS_FOLDER).as_posix() + "/" + plan[RELATIVE_PATH_COLUMN]
    components = scan_components(paths, workers=arguments.workers)
    components = components.join(plan[[LABEL_COLUMN, EVENT_TIME_COLUMN]], on=RECORD_COLUMN)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    components.to_csv(arguments.output, index=False)
    statuses = components.drop_duplicates(RECORD_COLUMN)[STATUS_COLUMN].value_counts()
    print(f"Records: {len(plan):,}; components read: {(components[STATUS_COLUMN] == READ_STATUS).sum():,}")
    print(statuses.to_string())
    print(f"Table written to {arguments.output}")


if __name__ == "__main__":
    main()
