"""Predictions per record of the cross-validation runs of the code of Shalabi et al. (2026).

Their ``main.py`` writes only metrics per fold, but saves the best model of every fold. The records of each fold
are deterministic: ``main.py`` seeds ``random`` before ``prepare_dataset`` draws and shuffles the records (read in
name order in the patched code), and ``generate_10_fold_cv_indices`` splits them with a fixed ``StratifiedKFold``.
This module repeats both steps with their own functions, reloads the saved model of each fold and predicts the
records of its test set, so that the errors can be compared record by record between two runs on the same
records (for example two versions of the images). The accuracy recomputed from the predictions must equal the
accuracy written by their code in every fold: ``check_against_results`` verifies it.

Layout of a run: ``<run dir>/saved_models/best_<model name>_fold<k>.pth`` and ``<run dir>/results/``.
"""

from __future__ import annotations

from contextlib import contextmanager
import importlib.util
from pathlib import Path
import random
import sys
from collections.abc import Iterator
from types import ModuleType

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

SOURCE_FOLDER = "src"
SAVED_MODELS_FOLDER = "saved_models"
MODEL_FILE_FORMAT = "best_{model_name}_fold{fold}.pth"
COMPONENT_KEY = "HNE"
FILE_NAME_SEPARATOR = "_"
RECORD_POSITION_IN_NAME = 2
DECISION_THRESHOLD = 0.5
PREDICTION_BATCH_SIZE = 256
SHALABI_MODULES = ("dataset", "models", "metrics", "train_eval")


@contextmanager
def shalabi_modules(shalabi_dir: Path) -> Iterator[dict[str, ModuleType]]:
    """Import the modules of the code of Shalabi et al. from its ``src`` folder, for the duration of the block.

    Their modules import each other by plain names (``from models import ...``): the folder is put on the path and
    the modules are removed from ``sys.modules`` afterwards, so that their generic names do not linger.

    Args:
        shalabi_dir: Root of their code (with ``src/``).

    Yields:
        The modules ``dataset``, ``models`` and ``train_eval`` by name.

    Raises:
        FileNotFoundError: If a module is missing.
    """
    source = shalabi_dir / SOURCE_FOLDER
    missing = [name for name in SHALABI_MODULES if not (source / f"{name}.py").is_file()]
    if missing:
        raise FileNotFoundError(f"Modules {missing} not found in {source}.")
    previous = {name: sys.modules.pop(name) for name in SHALABI_MODULES if name in sys.modules}
    sys.path.insert(0, str(source))
    try:
        modules = {}
        for name in ("dataset", "models", "train_eval"):
            spec = importlib.util.spec_from_file_location(name, source / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            modules[name] = module
        yield modules
    finally:
        sys.path.remove(str(source))
        for name in SHALABI_MODULES:
            sys.modules.pop(name, None)
        sys.modules.update(previous)


def record_of_sample(sample: dict) -> int:
    """Record index of a sample of their dataset, from the name of its files (``GQ_HNE_<record>.png``)."""
    return int(Path(sample[COMPONENT_KEY]).stem.split(FILE_NAME_SEPARATOR)[RECORD_POSITION_IN_NAME])


def reconstruct_splits(modules: dict[str, ModuleType], data_dir: Path, seed: int) -> tuple[list[dict], list[dict]]:
    """Records and folds of a run, drawn as ``main.py`` of Shalabi et al. does.

    Args:
        modules: Their modules (``shalabi_modules``).
        data_dir: Image export of the run (with the class folders).
        seed: Seed of the run.

    Returns:
        Tuple (samples in the order of their dataset, list of folds with ``train_idx``, ``val_idx`` and ``test_idx``).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    samples = modules["dataset"].prepare_dataset(str(data_dir))
    labels = [sample["label"] for sample in samples]
    return samples, modules["train_eval"].generate_10_fold_cv_indices(labels)


def fold_predictions(run_dir: Path, data_dir: Path, shalabi_dir: Path, seed: int, model_name: str, n_folds: int,
                     device: str = "cpu") -> pd.DataFrame:
    """Probability of the bad class for the test records of every fold of a run.

    Args:
        run_dir: Working folder of the run (with ``saved_models/``).
        data_dir: Image export of the run.
        shalabi_dir: Root of their code.
        seed: Seed of the run.
        model_name: Model class of their ``models`` module, also the name in the model files.
        n_folds: Folds run.
        device: Device of the predictions.

    Returns:
        Table with the fold (from 1), the record, its label (1 = bad) and the predicted probability.

    Raises:
        FileNotFoundError: If the model of a fold is missing.
    """
    rows = []
    with shalabi_modules(shalabi_dir) as modules:
        samples, splits = reconstruct_splits(modules, data_dir, seed)
        dataset = modules["dataset"].SeismicDataset(samples)
        model = getattr(modules["models"], model_name)().to(device)
        for fold, split in enumerate(splits[:n_folds], start=1):
            model_path = run_dir / SAVED_MODELS_FOLDER / MODEL_FILE_FORMAT.format(model_name=model_name, fold=fold)
            if not model_path.is_file():
                raise FileNotFoundError(f"{model_path} not found.")
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()
            test_idx = [int(index) for index in split["test_idx"]]
            loader = DataLoader(Subset(dataset, test_idx), batch_size=PREDICTION_BATCH_SIZE, shuffle=False)
            probabilities = []
            with torch.no_grad():
                for images, _ in loader:
                    probabilities.append(model(images.to(device)).cpu().numpy().ravel())
            for index, probability in zip(test_idx, np.concatenate(probabilities)):
                rows.append({"fold": fold, "record": record_of_sample(samples[index]),
                             "label": int(samples[index]["label"]), "probability": float(probability)})
    return pd.DataFrame(rows)


def fold_accuracies(predictions: pd.DataFrame, threshold: float = DECISION_THRESHOLD) -> pd.Series:
    """Accuracy of every fold from the predictions, with the threshold of their ``test_model``.

    Args:
        predictions: Output of ``fold_predictions``.
        threshold: Probability above which a record is predicted bad.

    Returns:
        Accuracy per fold.
    """
    correct = (predictions["probability"] > threshold).astype(int) == predictions["label"]
    return correct.groupby(predictions["fold"]).mean()


def check_against_results(predictions: pd.DataFrame, results: pd.DataFrame, tolerance: float = 1e-9) -> pd.DataFrame:
    """Accuracy recomputed from the predictions against the accuracy written by their code, per fold.

    Args:
        predictions: Output of ``fold_predictions``.
        results: Their results table of the run (one row per fold, column ``test_accuracy``).
        tolerance: Largest difference accepted.

    Returns:
        Table per fold with both accuracies.

    Raises:
        ValueError: If an accuracy differs: the records or the models are not those of the run.
    """
    recomputed = fold_accuracies(predictions)
    written = pd.Series(results["test_accuracy"].to_numpy()[:len(recomputed)], index=recomputed.index)
    table = pd.DataFrame({"recomputed": recomputed, "written by their code": written})
    if not np.allclose(table["recomputed"], table["written by their code"], atol=tolerance, rtol=0.0):
        raise ValueError(f"Recomputed accuracies differ from those of the run:\n{table}")
    return table
