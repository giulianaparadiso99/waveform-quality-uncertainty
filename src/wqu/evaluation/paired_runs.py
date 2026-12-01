"""Paired comparison of cross-validation runs of the code of Shalabi et al. on two sets of images.

The same records, folds and seeds are run with the images of two chains of preprocessing steps
(``wqu.preprocessing.staged_figures``); each run is a working folder of the published ``main.py``,
which writes one row of test metrics per fold to ``results/<model name>_cv_results.csv``. The
difference of a metric between two chains, fold by fold and seed by seed, isolates the effect of the
steps in which the chains differ.

Layout of the runs: ``<runs dir>/<chain>/seed<seed>/`` (working folder of ``main.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RESULTS_FOLDER = "results"
RESULTS_FILE_FORMAT = "{model_name}_cv_results.csv"
SEED_FOLDER_FORMAT = "seed{seed}"
CHAIN_COLUMN = "chain"
SEED_COLUMN = "seed"
FOLD_COLUMN = "fold"
DEFAULT_CONFIDENCE = 0.95


def run_dir(runs_dir: Path, chain: str, seed: int) -> Path:
    """Working folder of the run of one chain with one seed.

    Args:
        runs_dir: Folder of all the runs.
        chain: Name of the chain (folder name).
        seed: Seed passed to ``main.py``.

    Returns:
        ``runs_dir/<chain>/seed<seed>``.
    """
    return runs_dir / chain / SEED_FOLDER_FORMAT.format(seed=seed)


def results_path(runs_dir: Path, chain: str, seed: int, model_name: str) -> Path:
    """Table of the test metrics per fold written by ``main.py`` in a run folder.

    Args:
        runs_dir: Folder of all the runs.
        chain: Name of the chain.
        seed: Seed of the run.
        model_name: Model name used by ``main.py`` in its file names (e.g. ``InceptionNet_like_model``).

    Returns:
        Path of the results table.
    """
    return run_dir(runs_dir, chain, seed) / RESULTS_FOLDER / RESULTS_FILE_FORMAT.format(model_name=model_name)


def completed_folds(path: Path) -> int:
    """Number of folds in a results table (0 if the table does not exist).

    Args:
        path: Results table written by ``main.py``.

    Returns:
        Number of rows.
    """
    return len(pd.read_csv(path)) if path.is_file() else 0


def cross_validation_results(runs_dir: Path, chains: Sequence[str], seeds: Sequence[int], model_name: str,
                             n_folds: int) -> pd.DataFrame:
    """Test metrics of every fold of every run.

    Args:
        runs_dir: Folder of all the runs.
        chains: Names of the chains.
        seeds: Seeds of the runs.
        model_name: Model name used by ``main.py`` in its file names.
        n_folds: Folds expected in each run.

    Returns:
        Table with the chain, the seed, the fold (from 1) and the metrics written by ``main.py``.

    Raises:
        FileNotFoundError: If some runs are missing or incomplete (the message lists them).
    """
    incomplete = [f"{chain}, seed {seed}" for chain in chains for seed in seeds
                  if completed_folds(results_path(runs_dir, chain, seed, model_name)) < n_folds]
    if incomplete:
        raise FileNotFoundError(f"Runs missing or with fewer than {n_folds} folds in {runs_dir}: {incomplete}.")
    tables = []
    for chain in chains:
        for seed in seeds:
            table = pd.read_csv(results_path(runs_dir, chain, seed, model_name)).iloc[:n_folds]
            table.insert(0, FOLD_COLUMN, np.arange(1, len(table) + 1))
            table.insert(0, SEED_COLUMN, seed)
            table.insert(0, CHAIN_COLUMN, chain)
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


def paired_differences(results: pd.DataFrame, chain: str, reference: str, metric: str) -> pd.Series:
    """Difference of a metric between two chains on the same seed and fold.

    Args:
        results: Output of ``cross_validation_results``.
        chain: Chain whose metric is compared.
        reference: Reference chain.
        metric: Metric column (e.g. ``test_auc``).

    Returns:
        Series indexed by (seed, fold): metric of ``chain`` minus metric of ``reference``.

    Raises:
        KeyError: If the metric is not in the results.
        ValueError: If the two chains have no seed and fold in common.
    """
    if metric not in results.columns:
        raise KeyError(f"Unknown metric '{metric}'; available: {list(results.columns)}.")
    by_run = results.set_index([CHAIN_COLUMN, SEED_COLUMN, FOLD_COLUMN])[metric]
    differences = (by_run.loc[chain] - by_run.loc[reference]).dropna()
    if differences.empty:
        raise ValueError(f"No seed and fold in common between '{chain}' and '{reference}'.")
    return differences.rename(f"{metric}: {chain} - {reference}")


def difference_summary(differences: pd.Series, confidence: float = DEFAULT_CONFIDENCE) -> dict[str, float]:
    """Mean of paired differences with a t confidence interval and the share of each sign.

    The folds of one seed share most of their training records, so the pairs are not independent:
    the interval is indicative (it tends to be too narrow).

    Args:
        differences: Output of ``paired_differences``.
        confidence: Confidence level of the interval.

    Returns:
        Number of pairs, mean, standard deviation, interval bounds and shares of positive, negative
        and zero differences.

    Raises:
        ValueError: If there are fewer than two differences.
    """
    values = differences.to_numpy(dtype=float)
    if len(values) < 2:
        raise ValueError("At least two paired differences are needed for an interval.")
    mean = float(values.mean())
    standard_error = float(stats.sem(values))
    half_width = float(stats.t.ppf(0.5 + confidence / 2, df=len(values) - 1)) * standard_error
    return {
        "pairs": len(values),
        "mean difference": mean,
        "standard deviation": float(values.std(ddof=1)),
        f"{confidence:.0%} interval, low": mean - half_width,
        f"{confidence:.0%} interval, high": mean + half_width,
        "share positive": float((values > 0).mean()),
        "share negative": float((values < 0).mean()),
        "share zero": float((values == 0).mean()),
    }
