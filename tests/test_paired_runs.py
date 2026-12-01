"""Tests of the stage export for the code of Shalabi et al. and of the paired comparison of runs."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from wqu.evaluation.paired_runs import (
    cross_validation_results,
    difference_summary,
    paired_differences,
    results_path,
)
from wqu.preprocessing.png_export import ClassFolder, export_stage_pngs, png_path

CLASS_FOLDERS = {0: ClassFolder(folder="GoodQuality", prefix="GQ"), 1: ClassFolder(folder="BadQuality", prefix="BQ")}
COMPONENTS = ("u", "v", "w")
CHANNELS = ("HNE", "HNN", "HNZ")
RECORDS = [101, 102, 103]
EMPTY_VALUE = 0.2
MODEL_NAME = "InceptionNet_like_model"


def _stage_folder(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Stage folder of grey-level PNG files; record 103 has no figure for component w."""
    path.mkdir()
    figures = pd.DataFrame({f"has_figure_{component}": True for component in COMPONENTS}, index=RECORDS)
    figures.loc[103, "has_figure_w"] = False
    for record in RECORDS:
        for position, component in enumerate(COMPONENTS):
            if figures.loc[record, f"has_figure_{component}"]:
                pixels = np.full((4, 5), record + position, dtype=np.uint8)
                Image.fromarray(pixels, mode="L").save(path / f"{record}_{component}.png")
    return figures, pd.Series([0, 1, 1], index=RECORDS, name="label")


def test_export_stage_pngs(tmp_path: Path) -> None:
    figures, labels = _stage_folder(tmp_path / "stage")
    table = export_stage_pngs(tmp_path / "stage", ".png", figures, labels, CLASS_FOLDERS, COMPONENTS, CHANNELS,
                              tmp_path / "export", EMPTY_VALUE)
    assert table["components_without_figure"].tolist() == [0, 0, 1]
    copied = np.asarray(Image.open(png_path(tmp_path / "export", CLASS_FOLDERS[1], "HNN", 102)))
    assert (copied == 103).all()
    empty = np.asarray(Image.open(png_path(tmp_path / "export", CLASS_FOLDERS[1], "HNZ", 103)))
    assert empty.shape == (4, 5) and (empty == round(255 * EMPTY_VALUE)).all()


def test_export_stage_pngs_refuses_tiff(tmp_path: Path) -> None:
    figures, labels = _stage_folder(tmp_path / "stage")
    with pytest.raises(ValueError):
        export_stage_pngs(tmp_path / "stage", ".tiff", figures, labels, CLASS_FOLDERS, COMPONENTS, CHANNELS,
                          tmp_path / "export", EMPTY_VALUE)


def _write_results(runs_dir: Path, chain: str, seed: int, aucs: list[float]) -> None:
    path = results_path(runs_dir, chain, seed, MODEL_NAME)
    path.parent.mkdir(parents=True)
    pd.DataFrame({"test_auc": aucs, "test_accuracy": aucs}).to_csv(path, index=False)


def test_paired_differences_and_summary(tmp_path: Path) -> None:
    _write_results(tmp_path, "reference", 1, [0.90, 0.80])
    _write_results(tmp_path, "tested", 1, [0.92, 0.79])
    results = cross_validation_results(tmp_path, ["reference", "tested"], [1], MODEL_NAME, 2)
    differences = paired_differences(results, "tested", "reference", "test_auc")
    np.testing.assert_allclose(differences.to_numpy(), [0.02, -0.01], atol=1e-12)
    summary = difference_summary(differences)
    assert summary["pairs"] == 2 and summary["share positive"] == 0.5
    assert summary["95% interval, low"] < summary["mean difference"] < summary["95% interval, high"]


def test_cross_validation_results_incomplete(tmp_path: Path) -> None:
    _write_results(tmp_path, "reference", 1, [0.9])
    with pytest.raises(FileNotFoundError):
        cross_validation_results(tmp_path, ["reference", "tested"], [1], MODEL_NAME, 2)
