"""Spectrogram images drawn as figures by ObsPy, as in the preprocessing script of Shalabi et al. (2026).

Their script draws each component with ``Trace.spectrogram(log=True, cmap='jet')`` on the converted
acceleration downloaded from ESM, saves the whole figure, and then crops the annotations, axis labels
and other elements so that only the time-frequency data are kept; the training code converts the
images to grey levels (PIL ``convert('L')``) and reduces them to 64 x 64. This module follows the
same steps:

1. the figure of ``obspy.Trace.spectrogram`` is drawn on a figure of the configured size and
   resolution (by default that of matplotlib, 640 x 480 pixels), with the window, overlap and
   zero-padding of the settings, ``log=True`` for the logarithmic frequency axis and
   ``dbscale=True`` for the decibel amplitude; ObsPy sets the time axis from 0 to the end of the
   trace, which leaves blank bands of half a window at both ends (wide for short records):
   ``figure_time_limits: windows`` limits the axis to the span of the windows instead;
2. the figure is cropped to the data area: the pixels inside the frame of the axes, the frame
   itself excluded;
3. the colours are converted to grey levels with PIL (ITU-R 601 luminance, 8 bits) and the image is
   reduced with the bilinear filter of PIL (the ``Resize`` of torchvision on PIL images);
4. the grey levels are divided by 255 and the rows are flipped, so that row 0 holds the lowest
   frequency as in the other images of the project.

The figures are drawn with the Agg canvas of matplotlib, without pyplot, so that they can be drawn
in parallel processes.
"""

from __future__ import annotations

import math

import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from obspy import Trace
from PIL import Image

from wqu.config import DECIBEL_AMPLITUDE, LOGARITHMIC_FREQUENCY_AXIS, WINDOW_TIME_LIMITS, ObspySpectrogramConfig

GREY_LEVELS = 255
POINTS_PER_INCH = 72.0
# ObsPy draws no spectrogram with fewer windows (it raises "Input signal too short").
MIN_WINDOWS = 2


def window_count(n_samples: int, settings: ObspySpectrogramConfig) -> int:
    """Number of spectrogram windows of a segment, as counted by ObsPy (matplotlib.mlab.specgram).

    Args:
        n_samples: Samples of the segment.
        settings: Image settings (window length and overlap).

    Returns:
        Number of windows (0 if the segment is shorter than one window).
    """
    if n_samples < settings.window_samples:
        return 0
    step = settings.window_samples - int(settings.window_samples * settings.overlap)
    return 1 + (n_samples - settings.window_samples) // step


def drawn_time_span(axes: Axes) -> tuple[float, float]:
    """First and last time covered by the spectrogram drawn by ObsPy on the axes.

    ObsPy draws a mesh of cells (``log=True``) or an image (``log=False``) centred on the windows.

    Args:
        axes: Axes holding the spectrogram.

    Returns:
        (start, end) in seconds.

    Raises:
        ValueError: If the axes hold neither a mesh nor an image.
    """
    if axes.collections:
        times = np.asarray(axes.collections[-1].get_coordinates())[..., 0]
        return float(times.min()), float(times.max())
    if axes.images:
        left, right, _, _ = axes.images[-1].get_extent()
        return float(min(left, right)), float(max(left, right))
    raise ValueError("The axes hold no spectrogram.")


def draw_spectrogram_figure(samples: np.ndarray, rate_hz: float, settings: ObspySpectrogramConfig) -> tuple[np.ndarray, Axes]:
    """Draw the ObsPy spectrogram figure of one component.

    Args:
        samples: Component samples at ``rate_hz``.
        rate_hz: Sampling rate.
        settings: Image settings (window, overlap, zero-padding, axes, colour scale, figure size).

    Returns:
        Tuple (RGBA pixels of the figure, shape (height, width, 4), uint8; axes of the spectrogram).

    Raises:
        ValueError: If the component has fewer than ``MIN_WINDOWS`` windows (raised by ObsPy).
    """
    figure = Figure(figsize=(settings.figure_width_px / settings.figure_dpi,
                             settings.figure_height_px / settings.figure_dpi), dpi=settings.figure_dpi)
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_subplot(111)
    trace = Trace(data=np.asarray(samples, dtype=np.float64), header={"sampling_rate": float(rate_hz)})
    trace.spectrogram(
        wlen=settings.window_samples / rate_hz,
        per_lap=settings.overlap,
        mult=float(settings.pad_factor),
        log=settings.frequency_axis == LOGARITHMIC_FREQUENCY_AXIS,
        dbscale=settings.amplitude_scale == DECIBEL_AMPLITUDE,
        cmap=colormaps[settings.figure_colormap],
        axes=axes,
        show=False,
    )
    if settings.figure_time_limits == WINDOW_TIME_LIMITS:
        axes.set_xlim(*drawn_time_span(axes))
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy(), axes


def data_area(axes: Axes, figure_height_px: int) -> tuple[slice, slice]:
    """Rows and columns of the figure inside the frame of the axes, the frame itself excluded.

    Args:
        axes: Axes of the drawn figure.
        figure_height_px: Height of the figure in pixels (the display coordinates start at the bottom).

    Returns:
        Tuple (row slice, column slice) of the pixel array of the figure.
    """
    extent = axes.get_window_extent()
    frame_px = max(spine.get_linewidth() for spine in axes.spines.values()) * axes.figure.dpi / POINTS_PER_INCH
    half_frame = frame_px / 2.0
    left, right = extent.x0 + half_frame, extent.x1 - half_frame
    top, bottom = figure_height_px - extent.y1 + half_frame, figure_height_px - extent.y0 - half_frame
    return slice(math.ceil(top), math.floor(bottom)), slice(math.ceil(left), math.floor(right))


def grey_image(rgba: np.ndarray, n_rows: int, n_columns: int) -> np.ndarray:
    """Grey levels of a colour image reduced to ``n_rows x n_columns``, as the code of Shalabi et al. reads them.

    Args:
        rgba: RGBA pixels, shape (height, width, 4), uint8.
        n_rows: Rows of the reduced image.
        n_columns: Columns of the reduced image.

    Returns:
        Array of shape (n_rows, n_columns) with grey levels in [0, 1], row 0 at the top of the figure.
    """
    grey = Image.fromarray(np.ascontiguousarray(rgba)).convert("L")
    reduced = grey.resize((n_columns, n_rows), resample=Image.Resampling.BILINEAR)
    return np.asarray(reduced, dtype=np.float32) / GREY_LEVELS


def lowest_colour_grey(colormap: str) -> float:
    """Grey level of the lowest colour of a colour scale (the image of a constant spectrogram).

    Args:
        colormap: Matplotlib colour scale.

    Returns:
        Grey level in [0, 1] given by the conversion of PIL.
    """
    rgba = np.round(np.asarray(colormaps[colormap](0.0)) * GREY_LEVELS).astype(np.uint8).reshape(1, 1, 4)
    return float(grey_image(rgba, 1, 1)[0, 0])


def cropped_figure(samples: np.ndarray, rate_hz: float, settings: ObspySpectrogramConfig) -> np.ndarray | None:
    """Colour pixels of the data area of the ObsPy figure of one component (steps 1 and 2).

    Args:
        samples: Component samples at ``rate_hz``.
        rate_hz: Sampling rate.
        settings: Image settings.

    Returns:
        RGBA pixels of the data area, shape (height, width, 4), uint8, highest frequency in the top row, or
        None if the component has fewer than ``MIN_WINDOWS`` windows (ObsPy draws no figure).
    """
    if window_count(len(samples), settings) < MIN_WINDOWS:
        return None
    rgba, axes = draw_spectrogram_figure(samples, rate_hz, settings)
    rows, columns = data_area(axes, rgba.shape[0])
    return rgba[rows, columns]


def figure_component_image(samples: np.ndarray, rate_hz: float, settings: ObspySpectrogramConfig) -> np.ndarray | None:
    """Image of one component from its ObsPy figure, axes cropped.

    Args:
        samples: Component samples at ``rate_hz``.
        rate_hz: Sampling rate.
        settings: Image settings.

    Returns:
        Array of shape (n_frequencies, n_times), grey levels in [0, 1] with the lowest frequency in row 0,
        or None if the component has fewer than ``MIN_WINDOWS`` windows (ObsPy draws no figure).
    """
    crop = cropped_figure(samples, rate_hz, settings)
    if crop is None:
        return None
    return grey_image(crop, settings.n_frequencies, settings.n_times)[::-1, :]
