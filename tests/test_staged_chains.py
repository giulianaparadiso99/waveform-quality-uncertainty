"""Tests of the chains of image steps with and without the stages saved."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from wqu.config import load_config
from wqu.preprocessing.staged_figures import (
    apply_steps,
    crop,
    file_name,
    grey,
    resize,
    step_folder,
    store_chain_outputs,
    store_figures,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
STORED_RATE_HZ = 200.0
COMPONENTS = "uvw"
STEPS = (resize(540, 540, "lanczos"), crop((67, 64, 484, 482)), grey(), resize(64, 64, "bilinear"))
PNG_FROM_STEP = 1
DURATIONS_S = (20, 8)
STORED_DURATION_S = 30
SEED = 0


@pytest.fixture(scope="module")
def drawing():
    """Records, batch source, preprocessing configuration and tolerance of two synthetic records."""
    config = load_config(CONFIG_PATH)
    settings = replace(config.preprocessing.obspy_spectrogram, rendering="figure", workers=1)
    preprocessing = replace(config.preprocessing, obspy_spectrogram=settings)
    records = pd.DataFrame({"original_sampling_rate_hz": [100.0, 200.0]}, index=[21, 22])
    rng = np.random.default_rng(SEED)
    samples = STORED_RATE_HZ * STORED_DURATION_S
    traces = np.stack([np.pad(rng.standard_normal((3, int(STORED_RATE_HZ * duration))),
                              ((0, 0), (0, int(samples - STORED_RATE_HZ * duration))))
                       for duration in DURATIONS_S])
    traces[1, 2] = 0.0

    def batch_source(selected: pd.DataFrame):
        yield selected, traces[[records.index.get_loc(record) for record in selected.index]]

    return records, batch_source, preprocessing, config.waveforms.zero_tolerance


def _outputs(folder: Path, suffix: str, table: pd.DataFrame) -> dict[tuple[int, str], np.ndarray]:
    """Pixels of every output of a chain."""
    return {(record, component): np.asarray(Image.open(folder / file_name(record, component, suffix)))
            for record, row in table.iterrows() for component in COMPONENTS if row[f"has_figure_{component}"]}


def test_same_images_with_and_without_stages(drawing, tmp_path: Path) -> None:
    records, batch_source, preprocessing, tolerance = drawing
    saved_dir, memory_dir = tmp_path / "saved", tmp_path / "memory"
    figures = store_figures(records, batch_source, STORED_RATE_HZ, preprocessing, tolerance, saved_dir, COMPONENTS)
    saved_folder, suffix = apply_steps(saved_dir, STEPS, figures, COMPONENTS, PNG_FROM_STEP)
    memory_folder, memory_suffix, table = store_chain_outputs(records, batch_source, STORED_RATE_HZ, preprocessing,
                                                              tolerance, memory_dir, COMPONENTS, STEPS, PNG_FROM_STEP)
    assert memory_suffix == suffix
    assert table.astype(str).equals(figures.astype(str))
    assert not table.loc[22, "has_figure_w"]
    saved, memory = _outputs(saved_folder, suffix, figures), _outputs(memory_folder, suffix, table)
    assert saved.keys() == memory.keys()
    assert all(np.array_equal(saved[key], memory[key]) for key in saved)
    assert not list(step_folder(memory_dir, ()).glob("*.tiff"))


def test_apply_steps_without_intermediate(drawing, tmp_path: Path) -> None:
    records, batch_source, preprocessing, tolerance = drawing
    figures = store_figures(records, batch_source, STORED_RATE_HZ, preprocessing, tolerance, tmp_path, COMPONENTS)
    folder, suffix = apply_steps(tmp_path, STEPS, figures, COMPONENTS, PNG_FROM_STEP, save_intermediate=False)
    assert len(list(folder.glob(f"*{suffix}"))) == int(figures.filter(like="has_figure").to_numpy().sum())
    assert not list(step_folder(tmp_path, STEPS[:1]).glob("*.*"))


def test_chain_without_steps_rejected(drawing, tmp_path: Path) -> None:
    records, batch_source, preprocessing, tolerance = drawing
    with pytest.raises(ValueError):
        store_chain_outputs(records, batch_source, STORED_RATE_HZ, preprocessing, tolerance, tmp_path, COMPONENTS,
                            (), None)
