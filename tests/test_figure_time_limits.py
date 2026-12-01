"""Tests of the time limits of the ObsPy figures and of the lossless saving of the stages."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from wqu.config import (
    TRACE_TIME_LIMITS,
    WINDOW_TIME_LIMITS,
    _build_obspy_spectrogram_config,
    load_config,
)
from wqu.preprocessing.obspy_features import SETTING_ATTRIBUTE_FORMAT, setting_attributes
from wqu.preprocessing.obspy_figure import draw_spectrogram_figure, drawn_time_span
from wqu.preprocessing.staged_figures import figure_data_box, save_image

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
RATE_HZ = 100.0
SHORT_DURATION_S = 8
WHITE_LEVEL = 240
SEED = 0


@pytest.fixture(scope="module")
def figure_config():
    """Preprocessing configuration with the figure rendering of the default configuration."""
    config = load_config(CONFIG_PATH)
    return replace(config.preprocessing, obspy_spectrogram=replace(config.preprocessing.obspy_spectrogram,
                                                                   rendering="figure"))


def _white_column_count(rgba: np.ndarray, box: tuple[int, int, int, int]) -> int:
    """Columns of the data area that are entirely white."""
    area = rgba[box[1]:box[3], box[0]:box[2], :3]
    return int((area >= WHITE_LEVEL).all(axis=(0, 2)).sum())


def test_default_variant_name_unchanged(figure_config) -> None:
    settings = figure_config.obspy_spectrogram
    assert settings.figure_time_limits == TRACE_TIME_LIMITS
    assert "windowspan" not in settings.variant_name
    assert "windowspan" in replace(settings, figure_time_limits=WINDOW_TIME_LIMITS).variant_name


def test_time_limits_attribute_only_when_not_default(figure_config) -> None:
    key = SETTING_ATTRIBUTE_FORMAT.format("figure_time_limits")
    assert key not in setting_attributes(figure_config)
    windows = replace(figure_config, obspy_spectrogram=replace(figure_config.obspy_spectrogram,
                                                               figure_time_limits=WINDOW_TIME_LIMITS))
    assert setting_attributes(windows)[key] == WINDOW_TIME_LIMITS


def test_invalid_time_limits_rejected(figure_config) -> None:
    section = {key: value for key, value in vars(figure_config.obspy_spectrogram).items()
               if not isinstance(value, tuple)}
    section["figure_time_limits"] = "everything"
    with pytest.raises(ValueError):
        _build_obspy_spectrogram_config(section)


def test_blank_bands_removed_with_window_limits(figure_config) -> None:
    samples = np.random.default_rng(SEED).standard_normal(int(RATE_HZ * SHORT_DURATION_S))
    trace_settings = figure_config.obspy_spectrogram
    window_settings = replace(trace_settings, figure_time_limits=WINDOW_TIME_LIMITS)
    trace_rgba, trace_axes = draw_spectrogram_figure(samples, RATE_HZ, trace_settings)
    window_rgba, _ = draw_spectrogram_figure(samples, RATE_HZ, window_settings)
    start, end = drawn_time_span(trace_axes)
    assert 0.0 < start < end < SHORT_DURATION_S
    assert _white_column_count(trace_rgba, figure_data_box(trace_settings)) > 0
    assert _white_column_count(window_rgba, figure_data_box(window_settings)) == 0


def test_save_image_lossless_tiff(tmp_path: Path) -> None:
    pixels = np.random.default_rng(SEED).integers(0, 256, size=(20, 30, 4), dtype=np.uint8)
    path = tmp_path / "image.tiff"
    save_image(Image.fromarray(pixels), path)
    with Image.open(path) as image:
        assert np.array_equal(np.asarray(image), pixels)
