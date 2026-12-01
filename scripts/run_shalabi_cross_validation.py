"""Run the cross-validation of Shalabi et al. on several image exports and seeds, one working folder per run.

Each run calls the published ``src/main.py`` (patched copy, see its ``CHANGES.md``) with the images of one
chain of preprocessing steps and one seed, in the folder ``<runs dir>/<chain>/seed<seed>``, where it writes
``saved_models/``, ``results/`` and the log ``training.log``. Runs whose results already hold every fold are
skipped, so the script can be started again after an interruption (an interrupted run starts from its first
fold).

Example, from the repository root:

    python scripts/run_shalabi_cross_validation.py \\
        --shalabi-dir "../Seismic-Signal-Quality-Assessment-" \\
        --export-dir data/shalabi_png/lanczos_effect \\
        --runs-dir data/shalabi_runs/lanczos_effect \\
        --chains bilinear64 lanczos540_bilinear64 --seeds 42 43 44
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from wqu.evaluation.paired_runs import completed_folds, results_path, run_dir

MAIN_SCRIPT = Path("src") / "main.py"
CLASS_FOLDERS = ("GoodQuality", "BadQuality")
LOG_FILE = "training.log"
# Model keys of main.py and the names it uses in its output files.
MODEL_NAMES = {
    "vgg": "VGG_like_model",
    "resnet": "ResNet_like_model",
    "inception": "InceptionNet_like_model",
}
MAX_FOLDS = 10
NON_INTERACTIVE_BACKEND = "Agg"


def parse_arguments() -> argparse.Namespace:
    """Command-line arguments of the script."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--shalabi-dir", type=Path, required=True, help="Root of the patched code (with src/main.py).")
    parser.add_argument("--export-dir", type=Path, required=True, help="Folder with one image export per chain.")
    parser.add_argument("--runs-dir", type=Path, required=True, help="Folder that receives the runs.")
    parser.add_argument("--chains", nargs="+", required=True, help="Names of the chains (subfolders of --export-dir).")
    parser.add_argument("--seeds", nargs="+", type=int, required=True, help="Seeds passed to main.py.")
    parser.add_argument("--model", choices=sorted(MODEL_NAMES), default="inception", help="Model to train.")
    parser.add_argument("--folds", type=int, default=MAX_FOLDS, help="Folds run, from the first.")
    return parser.parse_args()


def check_inputs(main_script: Path, export_dir: Path, chains: list[str], folds: int) -> None:
    """Check that the training script and the image exports exist.

    Args:
        main_script: Path of ``main.py``.
        export_dir: Folder with one export per chain.
        chains: Names of the chains.
        folds: Number of folds to run.

    Raises:
        FileNotFoundError: If ``main.py`` or the class folders of a chain are missing.
        ValueError: If the number of folds is outside 1 to 10.
    """
    if not main_script.is_file():
        raise FileNotFoundError(f"{main_script} not found: --shalabi-dir must be the root of the patched code.")
    missing = [str(export_dir / chain / folder) for chain in chains for folder in CLASS_FOLDERS
               if not (export_dir / chain / folder).is_dir()]
    if missing:
        raise FileNotFoundError(f"Image exports missing (run notebook 16 first): {missing}.")
    if not 1 <= folds <= MAX_FOLDS:
        raise ValueError(f"--folds must be between 1 and {MAX_FOLDS}.")


def run_training(main_script: Path, data_dir: Path, working_dir: Path, model: str, seed: int, folds: int) -> None:
    """Run ``main.py`` for one chain and one seed in its working folder, with its output in a log file.

    Args:
        main_script: Path of ``main.py``.
        data_dir: Image export of the chain (with the class folders).
        working_dir: Working folder of the run.
        model: Model key of ``main.py``.
        seed: Seed of the run.
        folds: Number of folds.

    Raises:
        RuntimeError: If ``main.py`` ends with an error (the message names the log file).
    """
    working_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(main_script.resolve()), "--data-dir", str(data_dir.resolve()),
               "--models", model, "--folds", str(folds), "--seed", str(seed)]
    environment = {**os.environ, "MPLBACKEND": NON_INTERACTIVE_BACKEND}
    log_path = working_dir / LOG_FILE
    with log_path.open("w") as log:
        completed = subprocess.run(command, cwd=working_dir, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                   check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"main.py failed for {working_dir} (exit code {completed.returncode}); see {log_path}.")


def main() -> None:
    """Run every chain with every seed, skipping the runs already complete."""
    arguments = parse_arguments()
    main_script = arguments.shalabi_dir / MAIN_SCRIPT
    check_inputs(main_script, arguments.export_dir, arguments.chains, arguments.folds)
    model_name = MODEL_NAMES[arguments.model]
    runs = [(seed, chain) for seed in arguments.seeds for chain in arguments.chains]
    for position, (seed, chain) in enumerate(runs, start=1):
        label = f"[{position}/{len(runs)}] {chain}, seed {seed}"
        if completed_folds(results_path(arguments.runs_dir, chain, seed, model_name)) >= arguments.folds:
            print(f"{label}: already complete")
            continue
        print(f"{label}: running", flush=True)
        run_training(main_script, arguments.export_dir / chain, run_dir(arguments.runs_dir, chain, seed),
                     arguments.model, seed, arguments.folds)
    print("All runs complete.")


if __name__ == "__main__":
    main()
