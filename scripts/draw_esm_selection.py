"""Draw the images of a selection of downloaded ESM records with the preprocessing of Shalabi et al. (2026).

For every record of the selection table (``wqu.data.shalabi_selection.selection_table``, written by notebook 24)
the HNE, HNN and HNZ traces are read from the downloaded ASDF file at their native sampling rate, drawn as ObsPy
spectrograms and passed through the reconstructed chain (crop, LANCZOS resizing, grey levels, bilinear resizing to
64 x 64, ``wqu.preprocessing.staged_figures.lanczos_chain``). Only the 64 x 64 images are saved, in
``<stage dir>/figures/<steps>/``, with the table of the records done: the script can be stopped (Ctrl+C) and started
again with the same command, and it continues where it stopped.

Example, from the repository root, keeping the Mac awake while it runs:

    caffeinate -i python scripts/draw_esm_selection.py \\
        --selection data/esm_flatfile/selections/shalabi_like.csv \\
        --stage-dir data/staged_figures/esm_flatfile_shalabi_like --workers 6
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from wqu.config import CV_GOOD_SOURCE, load_config
from wqu.data.esm_eventdata import store_file_chain_outputs
from wqu.data.shalabi_selection import COMPONENTS, ORIENTATION_COLUMNS, PATH_COLUMN, SELECTION_INDEX
from wqu.preprocessing.staged_figures import lanczos_chain

DEFAULT_CONFIG = Path("configs") / "default.yaml"
# First step saved as PNG (only the last step is saved), as in notebook 20.
PNG_FROM_STEP = 2


def parse_arguments() -> argparse.Namespace:
    """Command-line arguments of the script."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--selection", type=Path, required=True, help="CSV of the selected records.")
    parser.add_argument("--stage-dir", type=Path, required=True, help="Folder of the images and of their table.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Configuration of the project.")
    parser.add_argument("--workers", type=int, default=1, help="Processes drawing the figures.")
    parser.add_argument("--limit", type=int, default=None, help="Draw only the first records of the selection.")
    return parser.parse_args()


def read_selection(path: Path) -> pd.DataFrame:
    """Read a selection table, with the orientation codes as text.

    Args:
        path: CSV written by notebook 24.

    Returns:
        The selection, indexed by record.

    Raises:
        KeyError: If the path or an orientation column is missing.
    """
    selection = pd.read_csv(path, index_col=SELECTION_INDEX, dtype={column: str for column in ORIENTATION_COLUMNS})
    missing = [column for column in (PATH_COLUMN, *ORIENTATION_COLUMNS) if column not in selection.columns]
    if missing:
        raise KeyError(f"Columns missing from {path}: {missing}.")
    return selection


def main() -> None:
    """Draw the images of the selection and print where they are."""
    arguments = parse_arguments()
    if arguments.workers < 1:
        raise ValueError("--workers must be positive.")
    config = load_config(arguments.config)
    settings = replace(config.preprocessing.obspy_spectrogram, good_source=CV_GOOD_SOURCE, workers=arguments.workers)
    selection = read_selection(arguments.selection)
    if arguments.limit is not None:
        selection = selection.iloc[:arguments.limit]
    folder, suffix, table = store_file_chain_outputs(
        selection, selection[PATH_COLUMN], settings, arguments.stage_dir, COMPONENTS, ORIENTATION_COLUMNS,
        lanczos_chain(settings), PNG_FROM_STEP)
    done = table.index.isin(selection.index).sum()
    print(f"Records with images: {done:,} of {len(selection):,}; images ({suffix}) in {folder}")


if __name__ == "__main__":
    main()
