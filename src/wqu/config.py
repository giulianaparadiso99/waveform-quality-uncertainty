"""Loading and validation of the project configuration file.

The configuration is stored as YAML (see ``configs/default.yaml``) and converted
into immutable dataclasses, so that every module receives typed, validated
parameters instead of hardcoded values.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

VALID_DATA_SOURCES: tuple[str, ...] = ("seisbench", "local_csv")
VALID_WAVEFORM_SOURCES: tuple[str, ...] = ("dev_subset", "seisbench")
VALID_ENERGY_CRITERIA: tuple[str, ...] = ("quantile", "share_above")
VALID_ANCHOR_METHODS: tuple[str, ...] = ("pga", "envelope", "arias", "theoretical", "hybrid")
# anchored: fixed position of the anchor in the window (zeros where the window leaves the recording);
# clamped: the window is shifted, as little as possible, to lie inside the recorded data;
# full: no windowing, the window is the whole stored trace (data.waveform_length_s, padding included).
# The default (anchored) is also used when the configuration does not name a placement.
DEFAULT_WINDOW_PLACEMENT = "anchored"
# Network without time masking (the original architecture), also when the configuration does not say.
DEFAULT_TIME_MASKING = False
CLAMPED_WINDOW_PLACEMENT = "clamped"
FULL_WINDOW_PLACEMENT = "full"
VALID_WINDOW_PLACEMENTS: tuple[str, ...] = (DEFAULT_WINDOW_PLACEMENT, CLAMPED_WINDOW_PLACEMENT, FULL_WINDOW_PLACEMENT)
VALID_UNCERTAINTY_MEASURES: tuple[str, ...] = (
    "deterministic_entropy",
    "probability_std",
    "predictive_entropy",
    "mutual_information",
)
REQUIRED_LABELS: frozenset[int] = frozenset({0, 1})
# Network architecture: cred = convolutional-recurrent network adapted from CRED (default, also when the
# configuration does not name one); inception = convolutional network with Inception blocks adapted from the
# InceptionNet variant of Shalabi et al. (see wqu.models.inception).
CRED_ARCHITECTURE = "cred"
INCEPTION_ARCHITECTURE = "inception"
# shalabi_inception = the InceptionNet variant as in the code of Shalabi et al. (64 x 64 inputs, no time masking;
# see wqu.models.shalabi_inception).
SHALABI_INCEPTION_ARCHITECTURE = "shalabi_inception"
VALID_ARCHITECTURES: tuple[str, ...] = (CRED_ARCHITECTURE, INCEPTION_ARCHITECTURE, SHALABI_INCEPTION_ARCHITECTURE)
# Activation inside the Inception blocks of shalabi_inception: none = batch normalization of the concatenated
# branches only (as in the code of the paper); after_concat = batch normalization and ReLU of the concatenated
# branches; every_conv = batch normalization and ReLU after every convolution of the branches.
NO_BLOCK_ACTIVATION = "none"
AFTER_CONCAT_BLOCK_ACTIVATION = "after_concat"
EVERY_CONV_BLOCK_ACTIVATION = "every_conv"
VALID_BLOCK_ACTIVATIONS: tuple[str, ...] = (NO_BLOCK_ACTIVATION, AFTER_CONCAT_BLOCK_ACTIVATION, EVERY_CONV_BLOCK_ACTIVATION)
# Input representations: spectrogram and scalogram on the common grid (notebook 02), obspy_spectrogram = images in
# the style of Shalabi et al. (ObsPy spectrogram resized to a small fixed size; notebook 02d).
OBSPY_REPRESENTATION = "obspy_spectrogram"
VALID_REPRESENTATIONS: tuple[str, ...] = ("spectrogram", "scalogram", OBSPY_REPRESENTATION)
# Options of the obspy_spectrogram images (see wqu.preprocessing.obspy_spectrogram).
ORIGINAL_SAMPLING_RATE = "original"
STORED_SAMPLING_RATE = "stored"
VALID_OBSPY_SAMPLING_RATES: tuple[str, ...] = (ORIGINAL_SAMPLING_RATE, STORED_SAMPLING_RATE)
RECORDED_TIME_AXIS = "recorded"
WINDOW_TIME_AXIS = "window"
VALID_OBSPY_TIME_AXES: tuple[str, ...] = (RECORDED_TIME_AXIS, WINDOW_TIME_AXIS)
LINEAR_FREQUENCY_AXIS = "linear"
LOGARITHMIC_FREQUENCY_AXIS = "logarithmic"
VALID_OBSPY_FREQUENCY_AXES: tuple[str, ...] = (LINEAR_FREQUENCY_AXIS, LOGARITHMIC_FREQUENCY_AXIS)
DECIBEL_AMPLITUDE = "decibel"
LINEAR_AMPLITUDE = "linear"
VALID_OBSPY_AMPLITUDE_SCALES: tuple[str, ...] = (DECIBEL_AMPLITUDE, LINEAR_AMPLITUDE)
MIN_MAX_NORMALIZATION = "min_max"
NO_IMAGE_NORMALIZATION = "none"
VALID_OBSPY_NORMALIZATIONS: tuple[str, ...] = (MIN_MAX_NORMALIZATION, NO_IMAGE_NORMALIZATION)
NO_GRAYSCALE = "none"
VIRIDIS_LUMINANCE_GRAYSCALE = "viridis_luminance"
VALID_OBSPY_GRAYSCALES: tuple[str, ...] = (NO_GRAYSCALE, VIRIDIS_LUMINANCE_GRAYSCALE)
# array = image computed on the arrays (steps of wqu.preprocessing.obspy_spectrogram); figure = figure drawn by
# obspy.Trace.spectrogram, axes cropped, converted to grey levels and reduced (wqu.preprocessing.obspy_figure).
ARRAY_RENDERING = "array"
FIGURE_RENDERING = "figure"
VALID_OBSPY_RENDERINGS: tuple[str, ...] = (ARRAY_RENDERING, FIGURE_RENDERING)
# Defaults of the figure: colour scale of Shalabi et al., default figure size and resolution of matplotlib.
DEFAULT_FIGURE_COLORMAP = "jet"
DEFAULT_FIGURE_WIDTH_PX = 640
DEFAULT_FIGURE_HEIGHT_PX = 480
DEFAULT_FIGURE_DPI = 100
# Time axis of the figure: trace = from 0 to the end of the trace (ObsPy: blank bands of half a window at both ends);
# windows = the span covered by the spectrogram windows (no blank bands).
TRACE_TIME_LIMITS = "trace"
WINDOW_TIME_LIMITS = "windows"
VALID_FIGURE_TIME_LIMITS: tuple[str, ...] = (TRACE_TIME_LIMITS, WINDOW_TIME_LIMITS)
# Waveforms of the good records in the obspy_spectrogram images: cv = converted acceleration (ESM25GoodCV, as the bad
# records; default, also when the configuration does not say); mp = manually processed acceleration (ESM25GoodMP, read
# from the SeisBench server), to test a classifier that could recognize the processing instead of the quality.
CV_GOOD_SOURCE = "cv"
MP_GOOD_SOURCE = "mp"
VALID_GOOD_SOURCES: tuple[str, ...] = (CV_GOOD_SOURCE, MP_GOOD_SOURCE)
# Weight of the bad class in the loss: balanced = n_good / n_bad of the training records (default, also when the
# configuration does not say); none = unweighted loss.
BALANCED_CLASS_WEIGHTING = "balanced"
NO_CLASS_WEIGHTING = "none"
VALID_CLASS_WEIGHTINGS: tuple[str, ...] = (BALANCED_CLASS_WEIGHTING, NO_CLASS_WEIGHTING)
# Class balancing of the records: none = records used as they are; undersample = in the training and in the validation
# set, all the records of the rarer class and as many records of the other class drawn at random (as Shalabi et al.).
NO_CLASS_BALANCING = "none"
UNDERSAMPLE_CLASS_BALANCING = "undersample"
VALID_CLASS_BALANCINGS: tuple[str, ...] = (NO_CLASS_BALANCING, UNDERSAMPLE_CLASS_BALANCING)
# Standardization of the inputs: frequency = per-frequency mean and standard deviation of the training records
# (default, also when the configuration does not say); none = images used as stored.
FREQUENCY_STANDARDIZATION = "frequency"
NO_STANDARDIZATION = "none"
VALID_STANDARDIZATIONS: tuple[str, ...] = (FREQUENCY_STANDARDIZATION, NO_STANDARDIZATION)
# Grouping of the training/validation split: event = all the records of an event in the same set (default, also
# when the configuration does not name a grouping); record = records assigned one by one (no grouping), to measure
# how optimistic a split without grouping is. The record split is stored next to the event split, with a suffix.
EVENT_SPLIT_GROUPING = "event"
RECORD_SPLIT_GROUPING = "record"
VALID_SPLIT_GROUPINGS: tuple[str, ...] = (EVENT_SPLIT_GROUPING, RECORD_SPLIT_GROUPING)
RECORD_SPLIT_SUFFIX = "_by_record"


@dataclass(frozen=True)
class SubsetConfig:
    """One ESM25 subset (for example good or bad CV records)."""

    name: str
    seisbench_class: str
    repository_name: str
    local_metadata_file: str
    label: int


@dataclass(frozen=True)
class DataConfig:
    """Where and how the ESM25 data are read."""

    source: str
    local_metadata_dir: Path
    waveform_length_s: float
    seisbench_metadata_file: str
    dataset_options: Mapping[str, Any]
    subsets: tuple[SubsetConfig, ...]


@dataclass(frozen=True)
class ColumnsConfig:
    """Names of key columns and column groups used across modules."""

    label: str
    subset: str
    subset_index: str
    station_id: str
    event_id: str
    text: tuple[str, ...]
    datetime: tuple[str, ...]
    magnitude_priority: tuple[str, ...]


@dataclass(frozen=True)
class FeatureGroup:
    """A named group of numeric and categorical features."""

    name: str
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]


@dataclass(frozen=True)
class StratifiedComparison:
    """A variable whose bad rate is tabulated within the levels of a stratum."""

    variable: str
    stratum: str


@dataclass(frozen=True)
class SpatialConfig:
    """Columns and binning of the source-path and spatial overview."""

    magnitude_column: str
    distance_column: str
    year_column: str
    station_latitude_column: str
    station_longitude_column: str
    event_latitude_column: str
    event_longitude_column: str
    magnitude_start: float
    magnitude_stop: float
    magnitude_step: float
    distance_start_km: float
    distance_stop_km: float
    distance_n_bins: int
    map_extent_deg: tuple[float, float, float, float] | None
    map_margin_deg: float
    show_geography: bool


@dataclass(frozen=True)
class ExplorationConfig:
    """Parameters of the exploratory analysis."""

    feature_groups: tuple[FeatureGroup, ...]
    excluded_columns: tuple[str, ...]
    stratified_comparisons: tuple[StratifiedComparison, ...]
    n_splits: int
    target_encoding_smoothing: float
    n_quantile_bins: int
    top_categories: int
    max_discrete_levels: int
    min_stratum_count: int
    spatial: SpatialConfig
    n_waveform_examples: int
    random_seed: int


@dataclass(frozen=True)
class WaveformConfig:
    """Source and parameters of the waveform inspection."""

    source: str
    remote_url_template: str
    dev_subset_file: Path
    dev_subset_records_file: Path
    dev_subset_records_per_class: int
    dev_subset_max_records_per_event: int
    inspection_records_per_class: int | None
    batch_size: int
    zero_tolerance: float
    min_internal_gap_s: float
    spectrum_segment_s: float
    spectrum_top_sampling_rates: int
    random_seed: int


@dataclass(frozen=True)
class WindowSearchConfig:
    """Grid search over the analysis window around the PGA.

    Attributes:
        pre_anchor_s: Candidate lengths before the PGA.
        post_anchor_s: Candidate lengths after the PGA.
        max_padding_separation: Largest accepted separation (max of AUC and 1 - AUC)
            between the classes of the zero padding contained in the window, over the
            univariate measures and the padding classifier.
        exclude_empty_components: Exclude from the leakage tests the records with a
            component entirely without data.
        classifier_n_splits: Folds (grouped by event) of the padding classifier.
        classifier_mask_bins: Time bins of the window in the padding mask seen by the classifier.
        classifier_random_seed: Random seed of the folds and of the classifier.
        classifier_n_permutations: Label permutations used to estimate the separation
            reached by the classifier when the padding carries no class information.
        energy_reference_label: Label of the records on which the energy kept is measured.
        energy_criterion: ``quantile`` (a quantile of the energy fraction kept) or
            ``share_above`` (share of records keeping at least ``min_energy_fraction``).
        energy_quantile: Quantile used by the ``quantile`` criterion.
        min_energy_fraction: Threshold used by the ``share_above`` criterion.
        score_tolerance: Feasible windows whose energy score is within this amount of the
            best are considered equivalent; the shortest of them is selected.
    """

    pre_anchor_s: tuple[float, ...]
    post_anchor_s: tuple[float, ...]
    max_padding_separation: float
    exclude_empty_components: bool
    classifier_n_splits: int
    classifier_mask_bins: int
    classifier_random_seed: int
    classifier_n_permutations: int
    energy_reference_label: int
    energy_criterion: str
    energy_quantile: float
    min_energy_fraction: float
    score_tolerance: float


@dataclass(frozen=True)
class AnchoringConfig:
    """Comparison of the methods that place the analysis window.

    Attributes:
        methods: Methods to compare (see ``wqu.preprocessing.anchoring``).
        envelope_window_s: Moving-average length of the energy envelope.
        arias_fraction: Fraction of the cumulative energy defining the Arias anchor.
        distance_column: Metadata column with the source-station distance in km.
        phase_velocity_km_s: Velocity used for the theoretical arrival.
        hybrid_search_half_width_s: Half-width of the interval around the theoretical
            arrival in which the hybrid method looks for the envelope maximum.
        agreement_tolerance_s: Two anchors disagree when they differ by more than this.
        n_examples_per_class: Records per class shown where the configured anchor and the PGA disagree.
        gallery_records_per_class: Random records per class in the gallery of windows of every method.
    """

    methods: tuple[str, ...]
    envelope_window_s: float
    arias_fraction: float
    distance_column: str
    phase_velocity_km_s: float
    hybrid_search_half_width_s: float
    agreement_tolerance_s: float
    n_examples_per_class: int
    gallery_records_per_class: int


@dataclass(frozen=True)
class ObspySpectrogramConfig:
    """Images in the style of Shalabi et al. (``wqu.preprocessing.obspy_spectrogram``).

    Attributes:
        sampling_rate: ``original`` (each record resampled to its original sampling rate, at most the stored
            one) or ``stored`` (the rate of the stored traces).
        window_samples: Samples of the Hann window of the short-time Fourier transform (a power of two).
        overlap: Fraction of overlap between consecutive windows.
        pad_factor: Zero-padding of each window to ``pad_factor * window_samples`` samples (a power of two).
        time_axis: ``recorded`` (each component cut to its own recorded samples) or ``window`` (the window of
            ``preprocessing.window``, the same for the three components, zero padding included).
        frequency_axis: ``linear`` (from the first frequency above zero to the Nyquist frequency of the
            record) or ``logarithmic`` (between ``min_frequency_hz`` and ``max_frequency_hz``).
        min_frequency_hz: Lowest frequency of the logarithmic axis.
        max_frequency_hz: Highest frequency of the logarithmic axis.
        amplitude_scale: ``decibel`` (10 log10 of the power) or ``linear`` (square root of the power, the
            default of ObsPy).
        normalization: ``min_max`` (each component scaled to [0, 1] by its minimum and maximum) or ``none``.
        grayscale: ``viridis_luminance`` (scaled values drawn with the viridis colour scale of ObsPy and
            converted to grey levels with the ITU-R 601 luminance) or ``none`` (scaled values kept).
        n_frequencies: Rows of the stored image.
        n_times: Columns of the stored image.
        good_source: ``cv`` or ``mp`` (see ``VALID_GOOD_SOURCES``).
        mp_repository_name: Dataset folder of ESM25GoodMP on the SeisBench server (used with ``mp``).
        mp_components: Components of ESM25GoodMP used as the three channels (used with ``mp``).
        rendering: ``array`` (image computed on the arrays) or ``figure`` (figure of ``obspy.Trace.spectrogram``
            with axes cropped; ``frequency_axis: logarithmic`` gives ``log=True`` and ``amplitude_scale: decibel``
            gives ``dbscale=True``, while ``min_frequency_hz``, ``max_frequency_hz``, ``normalization`` and
            ``grayscale`` do not apply: the figure spans the frequencies of the record, its colour scale spans
            the minimum and maximum, and the grey levels are those of the colour scale).
        figure_colormap: Matplotlib colour scale of the figure (``figure`` rendering).
        figure_width_px: Width of the figure in pixels (``figure`` rendering).
        figure_height_px: Height of the figure in pixels (``figure`` rendering).
        figure_dpi: Resolution of the figure (``figure`` rendering).
        figure_time_limits: ``trace`` (time axis from 0 to the end of the trace, as drawn by ObsPy: blank bands
            of half a window at both ends, wide for short records) or ``windows`` (time axis limited to the span
            of the spectrogram windows, no blank bands) (``figure`` rendering).
        workers: Processes computing the images in parallel (does not change the images).
    """

    sampling_rate: str
    window_samples: int
    overlap: float
    pad_factor: int
    time_axis: str
    frequency_axis: str
    min_frequency_hz: float
    max_frequency_hz: float
    amplitude_scale: str
    normalization: str
    grayscale: str
    n_frequencies: int
    n_times: int
    good_source: str = CV_GOOD_SOURCE
    mp_repository_name: str | None = None
    mp_components: tuple[str, ...] = ()
    rendering: str = ARRAY_RENDERING
    figure_colormap: str = DEFAULT_FIGURE_COLORMAP
    figure_width_px: int = DEFAULT_FIGURE_WIDTH_PX
    figure_height_px: int = DEFAULT_FIGURE_HEIGHT_PX
    figure_dpi: int = DEFAULT_FIGURE_DPI
    figure_time_limits: str = TRACE_TIME_LIMITS
    workers: int = 1

    @property
    def variant_name(self) -> str:
        """Short name of the options that change the images, used as folder name of the feature file."""
        if self.rendering == FIGURE_RENDERING:
            return "_".join(
                (
                    f"figure{self.figure_width_px}x{self.figure_height_px}d{self.figure_dpi}",
                    self.figure_colormap,
                    *(("windowspan",) if self.figure_time_limits == WINDOW_TIME_LIMITS else ()),
                    self.sampling_rate,
                    self.time_axis,
                    self.frequency_axis,
                    self.amplitude_scale,
                    f"w{self.window_samples}o{self.overlap:g}p{self.pad_factor}",
                    f"{self.n_frequencies}x{self.n_times}",
                    *((f"good{self.good_source}",) if self.good_source != CV_GOOD_SOURCE else ()),
                )
            )
        frequency_axis = self.frequency_axis
        if frequency_axis == LOGARITHMIC_FREQUENCY_AXIS:
            frequency_axis += f"{self.min_frequency_hz:g}-{self.max_frequency_hz:g}"
        return "_".join(
            (
                self.sampling_rate,
                self.time_axis,
                frequency_axis,
                self.amplitude_scale,
                self.normalization,
                self.grayscale,
                f"w{self.window_samples}o{self.overlap:g}p{self.pad_factor}",
                f"{self.n_frequencies}x{self.n_times}",
                *((f"good{self.good_source}",) if self.good_source != CV_GOOD_SOURCE else ()),
            )
        )


@dataclass(frozen=True)
class PreprocessingConfig:
    """Parameters of the waveform-to-image preprocessing.

    ``window_placement`` is one of ``VALID_WINDOW_PLACEMENTS`` (see ``wqu.preprocessing.windowing``);
    ``trace_length_s`` is the fixed length of the stored traces (``data.waveform_length_s``), which
    is the window length of the ``full`` placement.
    """

    anchor_method: str
    window_placement: str
    trace_length_s: float
    pre_anchor_s: float
    post_anchor_s: float
    context_margin_s: float
    taper_fraction: float
    target_sampling_rate_hz: float
    antialias_corner_hz: float
    antialias_order: int
    min_frequency_hz: float
    max_frequency_hz: float
    n_frequencies: int
    n_times: int
    stft_window_cycles: float
    stft_window_type: str
    morlet_w0: float
    reference_power: float
    floor_power: float
    window_search: WindowSearchConfig
    anchoring: AnchoringConfig
    n_distribution_records: int
    distribution_plot_margin_db: float
    n_png_records_per_class: int
    output_dir: Path
    figures_dir: Path
    tables_dir: Path
    obspy_spectrogram: ObspySpectrogramConfig | None = None

    @property
    def window_length_s(self) -> float:
        """Length of the analysis window in seconds (the whole trace with the ``full`` placement)."""
        if self.window_placement == FULL_WINDOW_PLACEMENT:
            return self.trace_length_s
        return self.pre_anchor_s + self.post_anchor_s

    @property
    def stft_window_s(self) -> float:
        """Length of the STFT window in seconds."""
        return self.stft_window_cycles / self.min_frequency_hz

    @property
    def morlet_half_width_s(self) -> float:
        """Standard deviation of the Morlet envelope at the lowest frequency, in seconds."""
        return self.morlet_w0 / (2.0 * math.pi * self.min_frequency_hz)


@dataclass(frozen=True)
class SplitConfig:
    """Training/validation split of ESM25.

    Attributes:
        validation_fraction: Approximate share of records in the validation set; the
            split takes one fold of ``round(1 / validation_fraction)`` folds.
        random_seed: Random seed of the fold assignment.
        output_file: CSV file storing the split of every record (with a suffix for the record grouping).
        tables_dir: Output directory for the summary tables (a subfolder for the record grouping).
        grouping: ``event`` (records of an event in the same set) or ``record`` (no grouping).
    """

    validation_fraction: float
    random_seed: int
    output_file: Path
    tables_dir: Path
    grouping: str = EVENT_SPLIT_GROUPING

    @property
    def n_folds(self) -> int:
        """Number of folds whose first one is the validation set."""
        return round(1.0 / self.validation_fraction)


@dataclass(frozen=True)
class InceptionConfig:
    """Network with Inception blocks (``wqu.models.inception``).

    Attributes:
        stem_filters: Filters of the two convolutions of the stem (7 x 7 and 3 x 3, both stride 2).
        block_filters: Output channels of each Inception block (four branches of a quarter each).
        pool_after_blocks: Blocks (counted from 1) followed by a 3 x 3 max pooling with stride 2.
        block_dropout: Channel dropout rate after every Inception block.
        head_dropout: Dropout rate before the output layer.
    """

    stem_filters: int
    block_filters: tuple[int, ...]
    pool_after_blocks: tuple[int, ...]
    block_dropout: float
    head_dropout: float


@dataclass(frozen=True)
class ShalabiInceptionConfig:
    """InceptionNet variant of Shalabi et al. (``wqu.models.shalabi_inception``).

    Attributes:
        block_activation: Activation inside the Inception blocks (see ``VALID_BLOCK_ACTIVATIONS``).
        block_dropout: Channel dropout rate after every Inception block (0 = none, as in the paper).
        head_dropout: Dropout rate before the output layer.
    """

    block_activation: str
    block_dropout: float
    head_dropout: float


@dataclass(frozen=True)
class ModelConfig:
    """Convolutional-recurrent network adapted from CRED (Mousavi et al., 2019).

    Attributes:
        conv_filters: Filters of each convolutional stage.
        conv_kernels: Kernel size of the strided convolution opening each stage; the two
            convolutions of the residual block of the stage use ``kernel - 2``.
        recurrent_units: Hidden units per direction of the bidirectional LSTM layers.
        recurrent_layers: Number of bidirectional LSTM layers (residual from the second on).
        head_units: Units of the hidden dense layer of the classification head.
        conv_dropout: Channel dropout rate after each convolutional stage.
        recurrent_dropout: Dropout rate after each LSTM layer.
        head_dropout: Dropout rate in the classification head.
        residual_dropout: Channel dropout rate between the two convolutions of each residual block
            (0 = none, as in CRED).
        time_masking: Whether the network ignores the zero-padded time bins (inputs carry the
            time mask as an extra channel; see ``wqu.models.cred``).
        mc_samples: Stochastic forward passes used for MC dropout predictions.
        grad_cam_mc_samples: Stochastic passes used for each Grad-CAM map.
        grad_cam_records_per_class: Records per class shown in the Grad-CAM check.
        figures_dir: Output directory for the figures of the model checks.
        tables_dir: Output directory for the tables of the model checks.
        architecture: ``cred`` (the fields above), ``inception`` (the ``inception`` settings) or
            ``shalabi_inception`` (the ``shalabi_inception`` settings); with the Inception networks the CRED
            fields are unused, except time masking and the MC dropout settings.
        inception: Settings of the Inception network, or None when the configuration has none.
        shalabi_inception: Settings of the Shalabi Inception network, or None when the configuration has none.
    """

    conv_filters: tuple[int, ...]
    conv_kernels: tuple[int, ...]
    recurrent_units: int
    recurrent_layers: int
    head_units: int
    conv_dropout: float
    recurrent_dropout: float
    head_dropout: float
    residual_dropout: float
    time_masking: bool
    mc_samples: int
    grad_cam_mc_samples: int
    grad_cam_records_per_class: int
    figures_dir: Path
    tables_dir: Path
    architecture: str = CRED_ARCHITECTURE
    inception: InceptionConfig | None = None
    shalabi_inception: ShalabiInceptionConfig | None = None


@dataclass(frozen=True)
class RecordSelectionConfig:
    """Selection of the records used by the training experiments.

    A record is kept when it meets every configured criterion; an empty criterion keeps all records.
    The selection is applied after the split is attached, so the training and validation records of a
    selection are the selected records of the full split.

    Attributes:
        networks: Network codes to keep (empty: all networks).
        channel_code: Band and instrument code of the channels to keep, e.g. ``HN`` (None: all channels).
        orientations: Orientation codes of the u, v and w components to keep, e.g. ``(E, N, Z)``
            (empty: all orientations).
        min_magnitude: Smallest preferred magnitude to keep; records without magnitude are dropped
            (None: no magnitude criterion, records without magnitude kept).
    """

    networks: tuple[str, ...] = ()
    channel_code: str | None = None
    orientations: tuple[str, ...] = ()
    min_magnitude: float | None = None

    @property
    def is_empty(self) -> bool:
        """Whether the selection keeps every record."""
        return not self.networks and self.channel_code is None and not self.orientations and self.min_magnitude is None


@dataclass(frozen=True)
class TrainingConfig:
    """Training of the classifier.

    Attributes:
        representation: One of ``VALID_REPRESENTATIONS``.
        feature_source: Waveform source whose feature file is used (``dev_subset`` or ``seisbench``).
        batch_size: Records per batch.
        learning_rate: Initial learning rate of Adam.
        weight_decay: Weight decay of Adam.
        max_epochs: Largest number of epochs.
        lr_factor: Factor applied to the learning rate when the validation loss stalls.
        lr_patience: Epochs without improvement before reducing the learning rate.
        early_stopping_patience: Epochs without improvement before stopping.
        early_stopping_min_delta: Smallest decrease of the validation loss counted as an improvement
            (for early stopping and for saving the best model).
        resume: Resume the most recent unfinished run of the representation, if there is one.
        num_workers: Data-loading worker processes (0 = main process).
        device: ``auto`` (Apple GPU, then CUDA, then CPU), ``cpu``, ``mps`` or ``cuda``.
        random_seed: Seed of weights, batch order and dropout.
        calibration_bins: Bins of the expected calibration error.
        runs_dir: Directory where every run gets its own folder.
        class_weighting: Weight of the bad class in the loss (see ``VALID_CLASS_WEIGHTINGS``).
        class_balancing: Balancing of the classes in each set by undersampling (see ``VALID_CLASS_BALANCINGS``).
        standardization: Standardization of the inputs (see ``VALID_STANDARDIZATIONS``).
        record_selection: Records used by the experiments (all records when empty).
    """

    representation: str
    feature_source: str
    batch_size: int
    learning_rate: float
    weight_decay: float
    max_epochs: int
    lr_factor: float
    lr_patience: int
    early_stopping_patience: int
    early_stopping_min_delta: float
    resume: bool
    num_workers: int
    device: str
    random_seed: int
    calibration_bins: int
    runs_dir: Path
    class_weighting: str = BALANCED_CLASS_WEIGHTING
    class_balancing: str = NO_CLASS_BALANCING
    standardization: str = FREQUENCY_STANDARDIZATION
    record_selection: RecordSelectionConfig = field(default_factory=RecordSelectionConfig)


@dataclass(frozen=True)
class EvaluationConfig:
    """Evaluation of predictions and uncertainty of a training run.

    Attributes:
        run: Run folder name inside ``training.runs_dir``, or ``latest`` for the most
            recent run of ``training.representation``.
        uncertainty_measures: Uncertainty measures to compare (see ``VALID_UNCERTAINTY_MEASURES``).
        error_groups: Groups of equal size (by increasing uncertainty) of the error-rate analysis.
        min_retained_fraction: Smallest fraction of records kept in the rejection curves.
        retained_step: Step of the retained fraction in the rejection curves.
        reported_retained_fractions: Retained fractions listed in the summary table.
        random_repeats: Random orderings averaged for the random-rejection baseline.
        random_seed: Seed of the random orderings.
        distance_edges_km: Interior edges of the hypocentral-distance strata (the first and
            last strata are open).
        magnitude_edges: Interior edges of the magnitude strata.
        min_class_records: Records of each class needed for an AUC in the distance-magnitude grid.
        reference_min_magnitude: Smallest magnitude of the records selected as in a reference study
            (metrics on subsets of the validation set).
    """

    run: str
    uncertainty_measures: tuple[str, ...]
    error_groups: int
    min_retained_fraction: float
    retained_step: float
    reported_retained_fractions: tuple[float, ...]
    random_repeats: int
    random_seed: int
    distance_edges_km: tuple[float, ...]
    magnitude_edges: tuple[float, ...]
    min_class_records: int
    reference_min_magnitude: float


@dataclass(frozen=True)
class ExplanationConfig:
    """Grad-CAM analysis of a training run by prediction category.

    Records are grouped by correctness of the MC dropout prediction, level of
    uncertainty (below ``low_quantile``, above ``high_quantile`` or in between) and
    true class.

    Attributes:
        uncertainty_measure: Measure defining the uncertainty level (see ``VALID_UNCERTAINTY_MEASURES``).
        low_quantile: Records below this quantile of the measure have low uncertainty.
        high_quantile: Records above this quantile of the measure have high uncertainty.
        records_per_category: Records drawn per category for the single-record figures.
        mc_samples: MC dropout passes per Grad-CAM map.
        batch_size: Records per Grad-CAM batch.
        random_seed: Seed of the record draw.
        padding_boundary_margin_s: Padding within this distance of the recorded data is left out
            of the "far" padding of the padding checks.
        padding_group_edges: Upper limits of the groups of records by share of padding.
        map_color_percentile: Percentile of the values of the mean maps used as the top of their
            common colour scale (100 = the maximum; lower values saturate the few brightest pixels).
    """

    uncertainty_measure: str
    low_quantile: float
    high_quantile: float
    records_per_category: int
    mc_samples: int
    batch_size: int
    random_seed: int
    padding_boundary_margin_s: float
    padding_group_edges: tuple[float, ...]
    map_color_percentile: float


@dataclass(frozen=True)
class SearchConfig:
    """Hyperparameter search with Optuna (TPE sampler, median pruner), resumable.

    Every trial trains a model with the ``training`` settings, except the searched
    hyperparameters, on every fold of a cross-validation, and is scored by the mean over the
    folds of the best validation loss. Trials are pruned when their validation loss is worse
    than the median of earlier trials at the same epoch of the same fold.

    Attributes:
        study_name: Prefix of the study name; the full name adds the data and network variant
            and the number of folds (see ``wqu.training.search.variant_search``).
        n_trials: Trials to finish (completed or pruned), counting those of earlier sessions.
        cross_validation_folds: Number of folds k; 1 uses the saved training/validation split.
        save_fold_predictions: Save the deterministic predictions on the validation records of
            every finished fold of every trial.
        enqueue_baseline: Run first, as a reference, the configuration of the ``model`` and
            ``training`` sections (it must lie in the search space).
        learning_rate_range: Bounds of the initial learning rate (sampled on a log scale).
        conv_dropout_choices: Candidate channel dropout rates after the convolutional stages.
        recurrent_dropout_range: Bounds of the dropout rate after the LSTM layers.
        head_dropout_range: Bounds of the dropout rate in the head.
        residual_dropout_options: Whether dropout is also used inside the residual blocks
            (at the convolutional rate).
        conv_filters_choices: Candidate filters of the convolutional stages.
        recurrent_units_choices: Candidate hidden units of the LSTM layers.
        pruner_startup_trials: Trials completed before pruning starts.
        pruner_warmup_epochs: Epochs of every trial before it can be pruned.
        sampler_seed: Seed of the TPE sampler.
        heartbeat_interval_s: Interval of the trial heartbeat, used to detect interrupted trials.
        grace_period_s: Time without heartbeat after which a running trial counts as interrupted.
        max_retries: Times an interrupted trial is resumed.
        search_dir: Folder of the studies.
    """

    study_name: str
    n_trials: int
    cross_validation_folds: int
    save_fold_predictions: bool
    enqueue_baseline: bool
    learning_rate_range: tuple[float, float]
    conv_dropout_choices: tuple[float, ...]
    recurrent_dropout_range: tuple[float, float]
    head_dropout_range: tuple[float, float]
    residual_dropout_options: tuple[bool, ...]
    conv_filters_choices: tuple[tuple[int, ...], ...]
    recurrent_units_choices: tuple[int, ...]
    pruner_startup_trials: int
    pruner_warmup_epochs: int
    sampler_seed: int
    heartbeat_interval_s: int
    grace_period_s: int
    max_retries: int
    search_dir: Path


@dataclass(frozen=True)
class OutputConfig:
    """Output directories for figures and tables."""

    figures_dir: Path
    tables_dir: Path


@dataclass(frozen=True)
class LearningCurveConfig:
    """Learning curve used to choose the number of cross-validation folds.

    The configuration of the ``model`` and ``training`` sections is trained on fold 1 of the
    split, with growing shares of its training events; a power law fitted to the best
    validation losses gives the loss expected with the training set of each candidate
    number of folds. The training run on the whole training set is repeated with another
    seed, to measure the variability between runs.

    Attributes:
        training_shares: Shares of the training records used (1.0 = the whole training set of
            fold 1, which is the training set of 5-fold cross-validation).
        fold_candidates: Numbers of folds compared.
        subsample_seed: Seed of the random choice of the training events.
        repeat_seed_offset: Added to ``training.random_seed`` for the repeated run.
        loss_tolerance: Largest acceptable loss increase due to the smaller training set of
            k folds; None = the difference between the two runs on the whole training set.
        output_dir: Folder of the runs (one subfolder per study variant).
    """

    training_shares: tuple[float, ...]
    fold_candidates: tuple[int, ...]
    subsample_seed: int
    repeat_seed_offset: int
    loss_tolerance: float | None
    output_dir: Path


@dataclass(frozen=True)
class ProjectConfig:
    """Complete, validated project configuration."""

    data: DataConfig
    columns: ColumnsConfig
    exploration: ExplorationConfig
    waveforms: WaveformConfig
    preprocessing: PreprocessingConfig
    split: SplitConfig
    model: ModelConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    explanation: ExplanationConfig
    search: SearchConfig
    learning_curve: LearningCurveConfig
    output: OutputConfig


def _require(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    """Return ``mapping[key]`` or raise a KeyError naming the missing entry.

    Args:
        mapping: Parsed YAML section.
        key: Required key.
        context: Section name used in the error message.

    Returns:
        The value stored under ``key``.
    """
    if key not in mapping:
        raise KeyError(f"Missing configuration entry '{context}.{key}'.")
    return mapping[key]


def _resolve_path(raw_path: str, project_root: Path) -> Path:
    """Expand the user directory and make relative paths absolute against the project root.

    Symbolic links are not followed: a folder of the project replaced by a link (e.g. ``data/processed`` moved to an
    external disk) keeps its path in the project, so the folders derived from it (its parent, its siblings) stay in
    the project too.

    Args:
        raw_path: Path as written in the configuration file.
        project_root: Directory used as base for relative paths.

    Returns:
        Absolute path, with ``.`` and ``..`` removed.
    """
    path = Path(raw_path).expanduser()
    return path if path.is_absolute() else Path(os.path.normpath((project_root / path).absolute()))


def _as_str_tuple(values: Any, context: str) -> tuple[str, ...]:
    """Convert a YAML list of strings into a tuple, validating its type.

    Args:
        values: Parsed YAML value.
        context: Entry name used in the error message.

    Returns:
        Tuple of strings (empty when the entry is null).
    """
    if values is None:
        return ()
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise TypeError(f"Configuration entry '{context}' must be a list of strings.")
    return tuple(values)


def _build_data_config(section: Mapping[str, Any], project_root: Path) -> DataConfig:
    """Build and validate the ``data`` section.

    Args:
        section: Parsed ``data`` mapping.
        project_root: Base directory for relative paths.

    Returns:
        Validated DataConfig.
    """
    source = _require(section, "source", "data")
    if source not in VALID_DATA_SOURCES:
        raise ValueError(f"data.source must be one of {VALID_DATA_SOURCES}, got '{source}'.")

    subsets = tuple(
        SubsetConfig(
            name=_require(entry, "name", "data.subsets"),
            seisbench_class=_require(entry, "seisbench_class", "data.subsets"),
            repository_name=_require(entry, "repository_name", "data.subsets"),
            local_metadata_file=_require(entry, "local_metadata_file", "data.subsets"),
            label=int(_require(entry, "label", "data.subsets")),
        )
        for entry in _require(section, "subsets", "data")
    )
    labels = {subset.label for subset in subsets}
    names = [subset.name for subset in subsets]
    if labels != REQUIRED_LABELS or len(subsets) != len(REQUIRED_LABELS):
        raise ValueError("data.subsets must define exactly two subsets with labels 0 and 1.")
    if len(set(names)) != len(names):
        raise ValueError("data.subsets names must be unique.")

    dataset_options = section.get("dataset_options") or {}
    if not isinstance(dataset_options, Mapping):
        raise TypeError("data.dataset_options must be a mapping.")

    return DataConfig(
        source=source,
        local_metadata_dir=_resolve_path(_require(section, "local_metadata_dir", "data"), project_root),
        waveform_length_s=float(_require(section, "waveform_length_s", "data")),
        seisbench_metadata_file=_require(section, "seisbench_metadata_file", "data"),
        dataset_options=dict(dataset_options),
        subsets=subsets,
    )


def _build_columns_config(section: Mapping[str, Any]) -> ColumnsConfig:
    """Build the ``columns`` section.

    Args:
        section: Parsed ``columns`` mapping.

    Returns:
        ColumnsConfig.
    """
    return ColumnsConfig(
        label=_require(section, "label", "columns"),
        subset=_require(section, "subset", "columns"),
        subset_index=_require(section, "subset_index", "columns"),
        station_id=_require(section, "station_id", "columns"),
        event_id=_require(section, "event_id", "columns"),
        text=_as_str_tuple(section.get("text"), "columns.text"),
        datetime=_as_str_tuple(section.get("datetime"), "columns.datetime"),
        magnitude_priority=_as_str_tuple(
            _require(section, "magnitude_priority", "columns"), "columns.magnitude_priority"
        ),
    )


def _build_spatial_config(section: Mapping[str, Any]) -> SpatialConfig:
    """Build and validate the ``exploration.spatial`` section.

    Args:
        section: Parsed ``exploration.spatial`` mapping.

    Returns:
        Validated SpatialConfig.
    """
    context = "exploration.spatial"
    magnitude_bins = _require(section, "magnitude_bins", context)
    raw_extent = section.get("map_extent_deg")
    if raw_extent is not None and (not isinstance(raw_extent, list) or len(raw_extent) != 4):
        raise ValueError(f"{context}.map_extent_deg must be null or a list of four numbers.")
    map_extent = tuple(float(value) for value in raw_extent) if raw_extent is not None else None
    distance_bins = _require(section, "distance_bins_km", context)
    spatial = SpatialConfig(
        magnitude_column=_require(section, "magnitude_column", context),
        distance_column=_require(section, "distance_column", context),
        year_column=_require(section, "year_column", context),
        station_latitude_column=_require(section, "station_latitude_column", context),
        station_longitude_column=_require(section, "station_longitude_column", context),
        event_latitude_column=_require(section, "event_latitude_column", context),
        event_longitude_column=_require(section, "event_longitude_column", context),
        magnitude_start=float(_require(magnitude_bins, "start", f"{context}.magnitude_bins")),
        magnitude_stop=float(_require(magnitude_bins, "stop", f"{context}.magnitude_bins")),
        magnitude_step=float(_require(magnitude_bins, "step", f"{context}.magnitude_bins")),
        distance_start_km=float(_require(distance_bins, "start", f"{context}.distance_bins_km")),
        distance_stop_km=float(_require(distance_bins, "stop", f"{context}.distance_bins_km")),
        distance_n_bins=int(_require(distance_bins, "n_bins", f"{context}.distance_bins_km")),
        map_extent_deg=map_extent,
        map_margin_deg=float(_require(section, "map_margin_deg", context)),
        show_geography=bool(_require(section, "show_geography", context)),
    )
    if spatial.magnitude_step <= 0 or spatial.magnitude_stop <= spatial.magnitude_start:
        raise ValueError(f"{context}.magnitude_bins must have start < stop and a positive step.")
    if spatial.distance_start_km <= 0 or spatial.distance_stop_km <= spatial.distance_start_km:
        raise ValueError(f"{context}.distance_bins_km must satisfy 0 < start < stop.")
    if spatial.distance_n_bins < 1:
        raise ValueError(f"{context}.distance_bins_km.n_bins must be positive.")
    return spatial


def _build_exploration_config(section: Mapping[str, Any]) -> ExplorationConfig:
    """Build and validate the ``exploration`` section.

    Feature columns listed among ``excluded_columns`` raise a ValueError, so that
    a column encoding the quality decision cannot be used as a feature by mistake.

    Args:
        section: Parsed ``exploration`` mapping.

    Returns:
        Validated ExplorationConfig.
    """
    feature_groups = tuple(
        FeatureGroup(
            name=_require(entry, "name", "exploration.feature_groups"),
            numeric=_as_str_tuple(entry.get("numeric"), "exploration.feature_groups.numeric"),
            categorical=_as_str_tuple(entry.get("categorical"), "exploration.feature_groups.categorical"),
        )
        for entry in _require(section, "feature_groups", "exploration")
    )
    excluded_columns = _as_str_tuple(section.get("excluded_columns"), "exploration.excluded_columns")
    all_features = [column for group in feature_groups for column in group.numeric + group.categorical]
    leaking = sorted(set(all_features) & set(excluded_columns))
    if leaking:
        raise ValueError(f"Features listed in exploration.excluded_columns: {leaking}.")
    duplicated = sorted({column for column in all_features if all_features.count(column) > 1})
    if duplicated:
        raise ValueError(f"Features listed more than once: {duplicated}.")

    comparisons = tuple(
        StratifiedComparison(
            variable=_require(entry, "variable", "exploration.stratified_comparisons"),
            stratum=_require(entry, "stratum", "exploration.stratified_comparisons"),
        )
        for entry in section.get("stratified_comparisons") or []
    )

    n_splits = int(_require(section, "n_splits", "exploration"))
    if n_splits < 2:
        raise ValueError("exploration.n_splits must be at least 2.")

    return ExplorationConfig(
        feature_groups=feature_groups,
        excluded_columns=excluded_columns,
        stratified_comparisons=comparisons,
        n_splits=n_splits,
        target_encoding_smoothing=float(_require(section, "target_encoding_smoothing", "exploration")),
        n_quantile_bins=int(_require(section, "n_quantile_bins", "exploration")),
        top_categories=int(_require(section, "top_categories", "exploration")),
        max_discrete_levels=int(_require(section, "max_discrete_levels", "exploration")),
        min_stratum_count=int(_require(section, "min_stratum_count", "exploration")),
        spatial=_build_spatial_config(_require(section, "spatial", "exploration")),
        n_waveform_examples=int(_require(section, "n_waveform_examples", "exploration")),
        random_seed=int(_require(section, "random_seed", "exploration")),
    )


def _build_waveform_config(section: Mapping[str, Any], project_root: Path) -> WaveformConfig:
    """Build and validate the ``waveforms`` section.

    Args:
        section: Parsed ``waveforms`` mapping.
        project_root: Base directory for relative paths.

    Returns:
        Validated WaveformConfig.
    """
    source = _require(section, "source", "waveforms")
    if source not in VALID_WAVEFORM_SOURCES:
        raise ValueError(f"waveforms.source must be one of {VALID_WAVEFORM_SOURCES}, got '{source}'.")
    template = _require(section, "remote_url_template", "waveforms")
    if "{repository_name}" not in template:
        raise ValueError("waveforms.remote_url_template must contain '{repository_name}'.")
    inspection_records = section.get("inspection_records_per_class")
    waveforms = WaveformConfig(
        source=source,
        remote_url_template=template,
        dev_subset_file=_resolve_path(_require(section, "dev_subset_file", "waveforms"), project_root),
        dev_subset_records_file=_resolve_path(_require(section, "dev_subset_records_file", "waveforms"), project_root),
        dev_subset_records_per_class=int(_require(section, "dev_subset_records_per_class", "waveforms")),
        dev_subset_max_records_per_event=int(_require(section, "dev_subset_max_records_per_event", "waveforms")),
        inspection_records_per_class=int(inspection_records) if inspection_records is not None else None,
        batch_size=int(_require(section, "batch_size", "waveforms")),
        zero_tolerance=float(_require(section, "zero_tolerance", "waveforms")),
        min_internal_gap_s=float(_require(section, "min_internal_gap_s", "waveforms")),
        spectrum_segment_s=float(_require(section, "spectrum_segment_s", "waveforms")),
        spectrum_top_sampling_rates=int(_require(section, "spectrum_top_sampling_rates", "waveforms")),
        random_seed=int(_require(section, "random_seed", "waveforms")),
    )
    positive = {
        "dev_subset_records_per_class": waveforms.dev_subset_records_per_class,
        "dev_subset_max_records_per_event": waveforms.dev_subset_max_records_per_event,
        "batch_size": waveforms.batch_size,
        "spectrum_top_sampling_rates": waveforms.spectrum_top_sampling_rates,
    }
    non_positive = [name for name, value in positive.items() if value < 1]
    if non_positive:
        raise ValueError(f"waveforms entries must be positive: {non_positive}.")
    if waveforms.zero_tolerance < 0 or waveforms.min_internal_gap_s <= 0 or waveforms.spectrum_segment_s <= 0:
        raise ValueError("waveforms.zero_tolerance must be >= 0; min_internal_gap_s and spectrum_segment_s > 0.")
    return waveforms


def _as_positive_float_tuple(values: Any, context: str) -> tuple[float, ...]:
    """Convert a YAML list of numbers into a sorted tuple of unique non-negative floats.

    Args:
        values: Parsed YAML value.
        context: Entry name used in the error message.

    Returns:
        Sorted tuple of unique floats.
    """
    if not isinstance(values, list) or not values:
        raise TypeError(f"Configuration entry '{context}' must be a non-empty list of numbers.")
    converted = sorted({float(value) for value in values})
    if converted[0] < 0:
        raise ValueError(f"Configuration entry '{context}' must contain non-negative values.")
    return tuple(converted)


def _build_window_search_config(section: Mapping[str, Any]) -> WindowSearchConfig:
    """Build and validate the ``preprocessing.window_search`` section.

    Args:
        section: Parsed ``window_search`` mapping.

    Returns:
        Validated WindowSearchConfig.
    """
    context = "preprocessing.window_search"
    leakage = _require(section, "leakage", context)
    classifier = _require(leakage, "classifier", f"{context}.leakage")
    energy = _require(section, "energy", context)
    config = WindowSearchConfig(
        pre_anchor_s=_as_positive_float_tuple(_require(section, "pre_anchor_s", context), f"{context}.pre_anchor_s"),
        post_anchor_s=_as_positive_float_tuple(_require(section, "post_anchor_s", context), f"{context}.post_anchor_s"),
        max_padding_separation=float(_require(leakage, "max_separation", f"{context}.leakage")),
        exclude_empty_components=bool(_require(leakage, "exclude_empty_components", f"{context}.leakage")),
        classifier_n_splits=int(_require(classifier, "n_splits", f"{context}.leakage.classifier")),
        classifier_mask_bins=int(_require(classifier, "mask_bins", f"{context}.leakage.classifier")),
        classifier_random_seed=int(_require(classifier, "random_seed", f"{context}.leakage.classifier")),
        classifier_n_permutations=int(_require(classifier, "n_permutations", f"{context}.leakage.classifier")),
        energy_reference_label=int(_require(energy, "reference_label", f"{context}.energy")),
        energy_criterion=str(_require(energy, "criterion", f"{context}.energy")),
        energy_quantile=float(_require(energy, "quantile", f"{context}.energy")),
        min_energy_fraction=float(_require(energy, "min_fraction", f"{context}.energy")),
        score_tolerance=float(_require(section, "score_tolerance", context)),
    )
    problems = []
    if not 0.5 <= config.max_padding_separation <= 1.0:
        problems.append("leakage.max_separation must be in [0.5, 1]")
    if config.classifier_n_splits < 2:
        problems.append("leakage.classifier.n_splits must be at least 2")
    if config.classifier_mask_bins < 1:
        problems.append("leakage.classifier.mask_bins must be at least 1")
    if config.classifier_n_permutations < 1:
        problems.append("leakage.classifier.n_permutations must be at least 1")
    if config.energy_reference_label not in REQUIRED_LABELS:
        problems.append(f"energy.reference_label must be one of {sorted(REQUIRED_LABELS)}")
    if config.energy_criterion not in VALID_ENERGY_CRITERIA:
        problems.append(f"energy.criterion must be one of {VALID_ENERGY_CRITERIA}")
    if not 0.0 <= config.energy_quantile <= 1.0:
        problems.append("energy.quantile must be in [0, 1]")
    if not 0.0 < config.min_energy_fraction <= 1.0:
        problems.append("energy.min_fraction must be in (0, 1]")
    if config.score_tolerance < 0:
        problems.append("score_tolerance must be non-negative")
    if min(config.post_anchor_s) <= 0:
        problems.append("post_anchor_s values must be positive")
    if problems:
        raise ValueError(f"Invalid {context} configuration: " + "; ".join(problems) + ".")
    return config


def _build_anchoring_config(section: Mapping[str, Any]) -> AnchoringConfig:
    """Build and validate the ``preprocessing.anchoring`` section.

    Args:
        section: Parsed ``anchoring`` mapping.

    Returns:
        Validated AnchoringConfig.
    """
    context = "preprocessing.anchoring"
    theoretical = _require(section, "theoretical", context)
    config = AnchoringConfig(
        methods=_as_str_tuple(_require(section, "methods", context), f"{context}.methods"),
        envelope_window_s=float(_require(section, "envelope_window_s", context)),
        arias_fraction=float(_require(section, "arias_fraction", context)),
        distance_column=str(_require(theoretical, "distance_column", f"{context}.theoretical")),
        phase_velocity_km_s=float(_require(theoretical, "phase_velocity_km_s", f"{context}.theoretical")),
        hybrid_search_half_width_s=float(_require(section, "hybrid_search_half_width_s", context)),
        agreement_tolerance_s=float(_require(section, "agreement_tolerance_s", context)),
        n_examples_per_class=int(_require(section, "n_examples_per_class", context)),
        gallery_records_per_class=int(_require(section, "gallery_records_per_class", context)),
    )
    problems = []
    unknown = sorted(set(config.methods) - set(VALID_ANCHOR_METHODS))
    if unknown or not config.methods:
        problems.append(f"methods must be a non-empty subset of {VALID_ANCHOR_METHODS}, got unknown {unknown}")
    if config.envelope_window_s <= 0:
        problems.append("envelope_window_s must be positive")
    if not 0.0 < config.arias_fraction < 1.0:
        problems.append("arias_fraction must be in (0, 1)")
    if config.phase_velocity_km_s <= 0:
        problems.append("theoretical.phase_velocity_km_s must be positive")
    if config.hybrid_search_half_width_s <= 0 or config.agreement_tolerance_s <= 0:
        problems.append("hybrid_search_half_width_s and agreement_tolerance_s must be positive")
    if config.n_examples_per_class < 0 or config.gallery_records_per_class < 0:
        problems.append("n_examples_per_class and gallery_records_per_class must be non-negative")
    if problems:
        raise ValueError(f"Invalid {context} configuration: " + "; ".join(problems) + ".")
    return config


def _is_power_of_two(value: int) -> bool:
    """Whether a positive integer is a power of two."""
    return value > 0 and value & (value - 1) == 0


def _build_obspy_spectrogram_config(section: Mapping[str, Any]) -> ObspySpectrogramConfig:
    """Build and validate the ``preprocessing.obspy_spectrogram`` section.

    Args:
        section: Parsed ``preprocessing.obspy_spectrogram`` mapping.

    Returns:
        Validated ObspySpectrogramConfig.
    """
    context = "preprocessing.obspy_spectrogram"
    config = ObspySpectrogramConfig(
        sampling_rate=str(_require(section, "sampling_rate", context)),
        window_samples=int(_require(section, "window_samples", context)),
        overlap=float(_require(section, "overlap", context)),
        pad_factor=int(_require(section, "pad_factor", context)),
        time_axis=str(_require(section, "time_axis", context)),
        frequency_axis=str(_require(section, "frequency_axis", context)),
        min_frequency_hz=float(_require(section, "min_frequency_hz", context)),
        max_frequency_hz=float(_require(section, "max_frequency_hz", context)),
        amplitude_scale=str(_require(section, "amplitude_scale", context)),
        normalization=str(_require(section, "normalization", context)),
        grayscale=str(_require(section, "grayscale", context)),
        n_frequencies=int(_require(section, "n_frequencies", context)),
        n_times=int(_require(section, "n_times", context)),
        good_source=str(section.get("good_source", CV_GOOD_SOURCE)),
        mp_repository_name=section.get("mp_repository_name"),
        mp_components=tuple(str(component) for component in section.get("mp_components", ())),
        rendering=str(section.get("rendering", ARRAY_RENDERING)),
        figure_colormap=str(section.get("figure_colormap", DEFAULT_FIGURE_COLORMAP)),
        figure_width_px=int(section.get("figure_width_px", DEFAULT_FIGURE_WIDTH_PX)),
        figure_height_px=int(section.get("figure_height_px", DEFAULT_FIGURE_HEIGHT_PX)),
        figure_dpi=int(section.get("figure_dpi", DEFAULT_FIGURE_DPI)),
        figure_time_limits=str(section.get("figure_time_limits", TRACE_TIME_LIMITS)),
        workers=int(section.get("workers", 1)),
    )
    choices = (
        ("sampling_rate", config.sampling_rate, VALID_OBSPY_SAMPLING_RATES),
        ("time_axis", config.time_axis, VALID_OBSPY_TIME_AXES),
        ("frequency_axis", config.frequency_axis, VALID_OBSPY_FREQUENCY_AXES),
        ("amplitude_scale", config.amplitude_scale, VALID_OBSPY_AMPLITUDE_SCALES),
        ("normalization", config.normalization, VALID_OBSPY_NORMALIZATIONS),
        ("grayscale", config.grayscale, VALID_OBSPY_GRAYSCALES),
        ("good_source", config.good_source, VALID_GOOD_SOURCES),
        ("rendering", config.rendering, VALID_OBSPY_RENDERINGS),
        ("figure_time_limits", config.figure_time_limits, VALID_FIGURE_TIME_LIMITS),
    )
    problems = [f"{name} must be one of {valid}" for name, value, valid in choices if value not in valid]
    if min(config.figure_width_px, config.figure_height_px, config.figure_dpi) <= 0:
        problems.append("figure_width_px, figure_height_px and figure_dpi must be positive")
    if not config.figure_colormap.strip():
        problems.append("figure_colormap must name a matplotlib colour scale")
    if config.workers < 1:
        problems.append("workers must be at least 1")
    if config.good_source == MP_GOOD_SOURCE and (not config.mp_repository_name or not config.mp_components):
        problems.append("good_source: mp needs mp_repository_name and mp_components")
    if config.grayscale != NO_GRAYSCALE and config.normalization != MIN_MAX_NORMALIZATION:
        problems.append("grayscale needs normalization: min_max (the colour scale spans [0, 1])")
    if not _is_power_of_two(config.window_samples) or not _is_power_of_two(config.pad_factor):
        problems.append("window_samples and pad_factor must be powers of two")
    if not 0.0 <= config.overlap < 1.0:
        problems.append("overlap must be in [0, 1)")
    if not 0.0 < config.min_frequency_hz < config.max_frequency_hz:
        problems.append("requires 0 < min_frequency_hz < max_frequency_hz")
    if config.n_frequencies < 2 or config.n_times < 2:
        problems.append("n_frequencies and n_times must be at least 2")
    if problems:
        raise ValueError("Invalid obspy_spectrogram configuration: " + "; ".join(problems) + ".")
    return config


def _build_preprocessing_config(section: Mapping[str, Any], project_root: Path, trace_length_s: float) -> PreprocessingConfig:
    """Build and validate the ``preprocessing`` section.

    Checks that the frequency band fits below the anti-alias corner and the new
    Nyquist frequency, and that the context margin covers the STFT window and
    the Morlet wavelet at the lowest frequency.

    Args:
        section: Parsed ``preprocessing`` mapping.
        project_root: Base directory for relative paths.
        trace_length_s: Fixed length of the stored traces (``data.waveform_length_s``).

    Returns:
        Validated PreprocessingConfig.
    """
    context = "preprocessing"
    window = _require(section, "window", context)
    resampling = _require(section, "resampling", context)
    grid = _require(section, "grid", context)
    stft = _require(section, "stft", context)
    cwt = _require(section, "cwt", context)
    decibel = _require(section, "decibel", context)
    config = PreprocessingConfig(
        anchor_method=str(_require(window, "anchor", f"{context}.window")),
        window_placement=str(window.get("placement", DEFAULT_WINDOW_PLACEMENT)),
        trace_length_s=trace_length_s,
        pre_anchor_s=float(_require(window, "pre_anchor_s", f"{context}.window")),
        post_anchor_s=float(_require(window, "post_anchor_s", f"{context}.window")),
        context_margin_s=float(_require(window, "context_margin_s", f"{context}.window")),
        taper_fraction=float(_require(window, "taper_fraction", f"{context}.window")),
        target_sampling_rate_hz=float(_require(resampling, "target_sampling_rate_hz", f"{context}.resampling")),
        antialias_corner_hz=float(_require(resampling, "antialias_corner_hz", f"{context}.resampling")),
        antialias_order=int(_require(resampling, "antialias_order", f"{context}.resampling")),
        min_frequency_hz=float(_require(grid, "min_frequency_hz", f"{context}.grid")),
        max_frequency_hz=float(_require(grid, "max_frequency_hz", f"{context}.grid")),
        n_frequencies=int(_require(grid, "n_frequencies", f"{context}.grid")),
        n_times=int(_require(grid, "n_times", f"{context}.grid")),
        stft_window_cycles=float(_require(stft, "window_cycles", f"{context}.stft")),
        stft_window_type=str(_require(stft, "window_type", f"{context}.stft")),
        morlet_w0=float(_require(cwt, "morlet_w0", f"{context}.cwt")),
        reference_power=float(_require(decibel, "reference_power", f"{context}.decibel")),
        floor_power=float(_require(decibel, "floor_power", f"{context}.decibel")),
        window_search=_build_window_search_config(_require(section, "window_search", context)),
        anchoring=_build_anchoring_config(_require(section, "anchoring", context)),
        n_distribution_records=int(_require(section, "n_distribution_records", context)),
        distribution_plot_margin_db=float(_require(section, "distribution_plot_margin_db", context)),
        n_png_records_per_class=int(_require(section, "n_png_records_per_class", context)),
        output_dir=_resolve_path(_require(section, "output_dir", context), project_root),
        figures_dir=_resolve_path(_require(section, "figures_dir", context), project_root),
        tables_dir=_resolve_path(_require(section, "tables_dir", context), project_root),
        obspy_spectrogram=(_build_obspy_spectrogram_config(section["obspy_spectrogram"])
                           if section.get("obspy_spectrogram") is not None else None),
    )
    nyquist_hz = config.target_sampling_rate_hz / 2.0
    problems = []
    if not 0.0 < config.min_frequency_hz < config.max_frequency_hz:
        problems.append("grid requires 0 < min_frequency_hz < max_frequency_hz")
    if config.max_frequency_hz > config.antialias_corner_hz:
        problems.append("max_frequency_hz must not exceed antialias_corner_hz")
    if config.antialias_corner_hz >= nyquist_hz:
        problems.append("antialias_corner_hz must be below the target Nyquist frequency")
    if config.anchor_method not in VALID_ANCHOR_METHODS:
        problems.append(f"window.anchor must be one of {VALID_ANCHOR_METHODS}")
    if config.window_placement not in VALID_WINDOW_PLACEMENTS:
        problems.append(f"window.placement must be one of {VALID_WINDOW_PLACEMENTS}")
    if config.pre_anchor_s < 0 or config.post_anchor_s <= 0:
        problems.append("window requires pre_anchor_s >= 0 and post_anchor_s > 0")
    if config.context_margin_s < max(config.stft_window_s / 2.0, 2.0 * config.morlet_half_width_s):
        problems.append(
            "context_margin_s must be at least half the STFT window "
            f"({config.stft_window_s / 2.0:.1f} s) and twice the Morlet half-width "
            f"({2.0 * config.morlet_half_width_s:.1f} s)"
        )
    if not 0.0 <= config.taper_fraction < 0.5:
        problems.append("taper_fraction must be in [0, 0.5)")
    if config.n_frequencies < 2 or config.n_times < 2:
        problems.append("grid sizes must be at least 2")
    if config.reference_power <= 0 or config.floor_power <= 0:
        problems.append("reference_power and floor_power must be positive")
    if problems:
        raise ValueError("Invalid preprocessing configuration: " + "; ".join(problems) + ".")
    return config


def _build_split_config(section: Mapping[str, Any], project_root: Path) -> SplitConfig:
    """Build and validate the ``split`` section.

    Args:
        section: Parsed ``split`` mapping.
        project_root: Base directory for relative paths.

    Returns:
        Validated SplitConfig.
    """
    grouping = str(section.get("grouping", EVENT_SPLIT_GROUPING))
    if grouping not in VALID_SPLIT_GROUPINGS:
        raise ValueError(f"split.grouping must be one of {VALID_SPLIT_GROUPINGS}, got '{grouping}'.")
    output_file = _resolve_path(_require(section, "output_file", "split"), project_root)
    tables_dir = _resolve_path(_require(section, "tables_dir", "split"), project_root)
    if grouping == RECORD_SPLIT_GROUPING:
        output_file = output_file.with_name(f"{output_file.stem}{RECORD_SPLIT_SUFFIX}{output_file.suffix}")
        tables_dir = tables_dir / RECORD_SPLIT_SUFFIX.lstrip("_")
    config = SplitConfig(
        validation_fraction=float(_require(section, "validation_fraction", "split")),
        random_seed=int(_require(section, "random_seed", "split")),
        output_file=output_file,
        tables_dir=tables_dir,
        grouping=grouping,
    )
    if not 0.0 < config.validation_fraction <= 0.5:
        raise ValueError("split.validation_fraction must be in (0, 0.5].")
    return config


def _as_int_tuple(values: Any, context: str) -> tuple[int, ...]:
    """Convert a YAML list of integers into a tuple, validating its type.

    Args:
        values: Parsed YAML value.
        context: Entry name used in the error message.

    Returns:
        Tuple of integers.
    """
    if not isinstance(values, list) or not values or not all(isinstance(value, int) for value in values):
        raise TypeError(f"Configuration entry '{context}' must be a non-empty list of integers.")
    return tuple(values)


def _build_inception_config(section: Mapping[str, Any]) -> InceptionConfig:
    """Build and validate the ``model.inception`` section.

    Args:
        section: Parsed ``model.inception`` mapping.

    Returns:
        Validated InceptionConfig.
    """
    context = "model.inception"
    pool_after_blocks = _require(section, "pool_after_blocks", context)
    config = InceptionConfig(
        stem_filters=int(_require(section, "stem_filters", context)),
        block_filters=_as_int_tuple(_require(section, "block_filters", context), f"{context}.block_filters"),
        pool_after_blocks=(_as_int_tuple(pool_after_blocks, f"{context}.pool_after_blocks")
                           if pool_after_blocks else ()),
        block_dropout=float(_require(section, "block_dropout", context)),
        head_dropout=float(_require(section, "head_dropout", context)),
    )
    problems = []
    if config.stem_filters < 1 or not config.block_filters:
        problems.append("stem_filters must be positive and block_filters non-empty")
    if any(filters < 8 or filters % 8 for filters in config.block_filters):
        problems.append("block_filters must be multiples of 8 (branches of a quarter, reductions of an eighth)")
    if any(not 1 <= block <= len(config.block_filters) for block in config.pool_after_blocks):
        problems.append("pool_after_blocks must name blocks between 1 and the number of blocks")
    if not all(0.0 <= rate < 1.0 for rate in (config.block_dropout, config.head_dropout)):
        problems.append("dropout rates must be in [0, 1)")
    if problems:
        raise ValueError("Invalid Inception configuration: " + "; ".join(problems) + ".")
    return config


def _build_shalabi_inception_config(section: Mapping[str, Any]) -> ShalabiInceptionConfig:
    """Build and validate the ``model.shalabi_inception`` section.

    Args:
        section: Parsed ``model.shalabi_inception`` mapping.

    Returns:
        Validated ShalabiInceptionConfig.
    """
    context = "model.shalabi_inception"
    config = ShalabiInceptionConfig(
        block_activation=str(_require(section, "block_activation", context)),
        block_dropout=float(_require(section, "block_dropout", context)),
        head_dropout=float(_require(section, "head_dropout", context)),
    )
    problems = []
    if config.block_activation not in VALID_BLOCK_ACTIVATIONS:
        problems.append(f"block_activation must be one of {VALID_BLOCK_ACTIVATIONS}")
    if not all(0.0 <= rate < 1.0 for rate in (config.block_dropout, config.head_dropout)):
        problems.append("dropout rates must be in [0, 1)")
    if problems:
        raise ValueError("Invalid Shalabi Inception configuration: " + "; ".join(problems) + ".")
    return config


def _build_model_config(section: Mapping[str, Any], project_root: Path) -> ModelConfig:
    """Build and validate the ``model`` section.

    Args:
        section: Parsed ``model`` mapping.
        project_root: Base directory for relative paths.

    Returns:
        Validated ModelConfig.
    """
    context = "model"
    dropout = _require(section, "dropout", context)
    grad_cam = _require(section, "grad_cam", context)
    config = ModelConfig(
        conv_filters=_as_int_tuple(_require(section, "conv_filters", context), f"{context}.conv_filters"),
        conv_kernels=_as_int_tuple(_require(section, "conv_kernels", context), f"{context}.conv_kernels"),
        recurrent_units=int(_require(section, "recurrent_units", context)),
        recurrent_layers=int(_require(section, "recurrent_layers", context)),
        head_units=int(_require(section, "head_units", context)),
        conv_dropout=float(_require(dropout, "conv", f"{context}.dropout")),
        recurrent_dropout=float(_require(dropout, "recurrent", f"{context}.dropout")),
        head_dropout=float(_require(dropout, "head", f"{context}.dropout")),
        residual_dropout=float(_require(dropout, "residual", f"{context}.dropout")),
        time_masking=bool(section.get("time_masking", DEFAULT_TIME_MASKING)),
        mc_samples=int(_require(section, "mc_samples", context)),
        grad_cam_mc_samples=int(_require(grad_cam, "mc_samples", f"{context}.grad_cam")),
        grad_cam_records_per_class=int(_require(grad_cam, "records_per_class", f"{context}.grad_cam")),
        figures_dir=_resolve_path(_require(section, "figures_dir", context), project_root),
        tables_dir=_resolve_path(_require(section, "tables_dir", context), project_root),
        architecture=str(section.get("architecture", CRED_ARCHITECTURE)),
        inception=_build_inception_config(section["inception"]) if section.get("inception") is not None else None,
        shalabi_inception=(_build_shalabi_inception_config(section["shalabi_inception"])
                           if section.get("shalabi_inception") is not None else None),
    )
    problems = []
    if config.architecture not in VALID_ARCHITECTURES:
        problems.append(f"architecture must be one of {VALID_ARCHITECTURES}")
    if config.architecture == INCEPTION_ARCHITECTURE and config.inception is None:
        problems.append("the inception architecture needs the model.inception section")
    if config.architecture == SHALABI_INCEPTION_ARCHITECTURE and config.shalabi_inception is None:
        problems.append("the shalabi_inception architecture needs the model.shalabi_inception section")
    if config.architecture == SHALABI_INCEPTION_ARCHITECTURE and config.time_masking:
        problems.append("the shalabi_inception architecture has no time masking: set time_masking to false")
    if len(config.conv_filters) != len(config.conv_kernels):
        problems.append("conv_filters and conv_kernels must have the same length")
    if any(kernel < 3 or kernel % 2 == 0 for kernel in config.conv_kernels):
        problems.append("conv_kernels must be odd and at least 3")
    if min(config.conv_filters) < 1 or config.recurrent_units < 1 or config.head_units < 1:
        problems.append("filters and units must be positive")
    if config.recurrent_layers < 1:
        problems.append("recurrent_layers must be at least 1")
    rates = (config.conv_dropout, config.recurrent_dropout, config.head_dropout, config.residual_dropout)
    if not all(0.0 <= rate < 1.0 for rate in rates):
        problems.append("dropout rates must be in [0, 1)")
    if config.mc_samples < 1 or config.grad_cam_mc_samples < 2:
        problems.append("mc_samples must be at least 1 and grad_cam.mc_samples at least 2")
    if config.grad_cam_records_per_class < 1:
        problems.append("grad_cam.records_per_class must be at least 1")
    if problems:
        raise ValueError("Invalid model configuration: " + "; ".join(problems) + ".")
    return config


def _check_known_keys(section: Mapping[str, Any], config_class: type, context: str) -> None:
    """Reject the entries of a section that are not fields of its configuration class.

    A misspelled or wrongly indented entry would otherwise be ignored without notice, and its
    default would be used instead.

    Args:
        section: Parsed mapping.
        config_class: Dataclass whose field names are the accepted entries.
        context: Name of the section, for the error message.

    Raises:
        ValueError: If the section has entries that are not fields of the class.
    """
    unknown = sorted(set(section) - {item.name for item in fields(config_class)})
    if unknown:
        raise ValueError(f"Unknown entries in '{context}': {unknown} (misspelled or wrongly indented?).")


def _build_record_selection_config(section: Mapping[str, Any] | None) -> RecordSelectionConfig:
    """Build and validate the ``training.record_selection`` section.

    Args:
        section: Parsed mapping, or None when the section is absent (no selection).

    Returns:
        Validated RecordSelectionConfig.

    Raises:
        TypeError: If the section is not a mapping.
        ValueError: If the channel code is empty, the orientations are not three or the magnitude is not finite.
    """
    if section is None:
        return RecordSelectionConfig()
    if not isinstance(section, Mapping):
        raise TypeError("Configuration entry 'training.record_selection' must be a mapping.")
    context = "training.record_selection"
    _check_known_keys(section, RecordSelectionConfig, context)
    channel_code = section.get("channel_code")
    min_magnitude = section.get("min_magnitude")
    config = RecordSelectionConfig(
        networks=_as_str_tuple(section.get("networks"), f"{context}.networks"),
        channel_code=None if channel_code is None else str(channel_code),
        orientations=_as_str_tuple(section.get("orientations"), f"{context}.orientations"),
        min_magnitude=None if min_magnitude is None else float(min_magnitude),
    )
    problems = []
    if config.channel_code is not None and not config.channel_code.strip():
        problems.append("channel_code must be a non-empty code or null")
    if len(config.orientations) not in (0, 3):
        problems.append("orientations must list the codes of the u, v and w components, or be empty")
    if config.min_magnitude is not None and not math.isfinite(config.min_magnitude):
        problems.append("min_magnitude must be a finite number or null")
    if problems:
        raise ValueError(f"Invalid {context} configuration: " + "; ".join(problems) + ".")
    return config


def _build_training_config(section: Mapping[str, Any], project_root: Path) -> TrainingConfig:
    """Build and validate the ``training`` section.

    Args:
        section: Parsed ``training`` mapping.
        project_root: Base directory for relative paths.

    Returns:
        Validated TrainingConfig.

    Raises:
        ValueError: If the section has unknown entries or invalid values.
    """
    context = "training"
    _check_known_keys(section, TrainingConfig, context)
    config = TrainingConfig(
        representation=str(_require(section, "representation", context)),
        feature_source=str(_require(section, "feature_source", context)),
        batch_size=int(_require(section, "batch_size", context)),
        learning_rate=float(_require(section, "learning_rate", context)),
        weight_decay=float(_require(section, "weight_decay", context)),
        max_epochs=int(_require(section, "max_epochs", context)),
        lr_factor=float(_require(section, "lr_factor", context)),
        lr_patience=int(_require(section, "lr_patience", context)),
        early_stopping_patience=int(_require(section, "early_stopping_patience", context)),
        early_stopping_min_delta=float(_require(section, "early_stopping_min_delta", context)),
        resume=bool(_require(section, "resume", context)),
        num_workers=int(_require(section, "num_workers", context)),
        device=str(_require(section, "device", context)),
        random_seed=int(_require(section, "random_seed", context)),
        calibration_bins=int(_require(section, "calibration_bins", context)),
        runs_dir=_resolve_path(_require(section, "runs_dir", context), project_root),
        class_weighting=str(section.get("class_weighting", BALANCED_CLASS_WEIGHTING)),
        class_balancing=str(section.get("class_balancing", NO_CLASS_BALANCING)),
        standardization=str(section.get("standardization", FREQUENCY_STANDARDIZATION)),
        record_selection=_build_record_selection_config(section.get("record_selection")),
    )
    problems = []
    if config.representation not in VALID_REPRESENTATIONS:
        problems.append(f"representation must be one of {VALID_REPRESENTATIONS}")
    if config.class_weighting not in VALID_CLASS_WEIGHTINGS:
        problems.append(f"class_weighting must be one of {VALID_CLASS_WEIGHTINGS}")
    if config.class_balancing not in VALID_CLASS_BALANCINGS:
        problems.append(f"class_balancing must be one of {VALID_CLASS_BALANCINGS}")
    if config.standardization not in VALID_STANDARDIZATIONS:
        problems.append(f"standardization must be one of {VALID_STANDARDIZATIONS}")
    if config.feature_source not in VALID_WAVEFORM_SOURCES:
        problems.append(f"feature_source must be one of {VALID_WAVEFORM_SOURCES}")
    if config.device not in ("auto", "cpu", "mps", "cuda"):
        problems.append("device must be auto, cpu, mps or cuda")
    if min(config.batch_size, config.max_epochs, config.calibration_bins) < 1:
        problems.append("batch_size, max_epochs and calibration_bins must be positive")
    if config.learning_rate <= 0 or config.weight_decay < 0 or not 0.0 < config.lr_factor < 1.0:
        problems.append("learning_rate must be positive, weight_decay non-negative, lr_factor in (0, 1)")
    if min(config.lr_patience, config.early_stopping_patience, config.num_workers) < 0:
        problems.append("patiences and num_workers must be non-negative")
    if config.early_stopping_min_delta < 0:
        problems.append("early_stopping_min_delta must be non-negative")
    if problems:
        raise ValueError("Invalid training configuration: " + "; ".join(problems) + ".")
    return config


def _build_evaluation_config(section: Mapping[str, Any]) -> EvaluationConfig:
    """Build and validate the ``evaluation`` section.

    Args:
        section: Parsed ``evaluation`` mapping.

    Returns:
        Validated EvaluationConfig.
    """
    context = "evaluation"
    config = EvaluationConfig(
        run=str(_require(section, "run", context)),
        uncertainty_measures=_as_str_tuple(_require(section, "uncertainty_measures", context),
                                           f"{context}.uncertainty_measures"),
        error_groups=int(_require(section, "error_groups", context)),
        min_retained_fraction=float(_require(section, "min_retained_fraction", context)),
        retained_step=float(_require(section, "retained_step", context)),
        reported_retained_fractions=_as_positive_float_tuple(
            _require(section, "reported_retained_fractions", context), f"{context}.reported_retained_fractions"
        ),
        random_repeats=int(_require(section, "random_repeats", context)),
        random_seed=int(_require(section, "random_seed", context)),
        distance_edges_km=_as_positive_float_tuple(_require(section, "distance_edges_km", context),
                                                   f"{context}.distance_edges_km"),
        magnitude_edges=_as_positive_float_tuple(_require(section, "magnitude_edges", context),
                                                 f"{context}.magnitude_edges"),
        min_class_records=int(_require(section, "min_class_records", context)),
        reference_min_magnitude=float(_require(section, "reference_min_magnitude", context)),
    )
    problems = []
    unknown = sorted(set(config.uncertainty_measures) - set(VALID_UNCERTAINTY_MEASURES))
    if unknown or not config.uncertainty_measures:
        problems.append(f"uncertainty_measures must be a non-empty subset of {VALID_UNCERTAINTY_MEASURES}")
    if config.error_groups < 2 or config.random_repeats < 1:
        problems.append("error_groups must be at least 2 and random_repeats at least 1")
    if not 0.0 < config.min_retained_fraction < 1.0 or not 0.0 < config.retained_step < 1.0:
        problems.append("min_retained_fraction and retained_step must be in (0, 1)")
    if any(not config.min_retained_fraction <= fraction <= 1.0 for fraction in config.reported_retained_fractions):
        problems.append("reported_retained_fractions must lie between min_retained_fraction and 1")
    if config.min_class_records < 1:
        problems.append("min_class_records must be at least 1")
    if problems:
        raise ValueError("Invalid evaluation configuration: " + "; ".join(problems) + ".")
    return config


def _build_explanation_config(section: Mapping[str, Any]) -> ExplanationConfig:
    """Build and validate the ``explanation`` section.

    Args:
        section: Parsed ``explanation`` mapping.

    Returns:
        Validated ExplanationConfig.
    """
    context = "explanation"
    config = ExplanationConfig(
        uncertainty_measure=str(_require(section, "uncertainty_measure", context)),
        low_quantile=float(_require(section, "low_quantile", context)),
        high_quantile=float(_require(section, "high_quantile", context)),
        records_per_category=int(_require(section, "records_per_category", context)),
        mc_samples=int(_require(section, "mc_samples", context)),
        batch_size=int(_require(section, "batch_size", context)),
        random_seed=int(_require(section, "random_seed", context)),
        padding_boundary_margin_s=float(_require(section, "padding_boundary_margin_s", context)),
        padding_group_edges=tuple(float(value) for value in _require(section, "padding_group_edges", context)),
        map_color_percentile=float(_require(section, "map_color_percentile", context)),
    )
    problems = []
    if config.padding_boundary_margin_s < 0:
        problems.append("padding_boundary_margin_s must be non-negative")
    edges = config.padding_group_edges
    if not edges or not all(0.0 < value < 1.0 for value in edges) or any(b <= a for a, b in zip(edges, edges[1:])):
        problems.append("padding_group_edges must be increasing values in (0, 1)")
    if config.uncertainty_measure not in VALID_UNCERTAINTY_MEASURES:
        problems.append(f"uncertainty_measure must be one of {VALID_UNCERTAINTY_MEASURES}")
    if not 0.0 < config.low_quantile < config.high_quantile < 1.0:
        problems.append("quantiles must satisfy 0 < low_quantile < high_quantile < 1")
    if min(config.records_per_category, config.mc_samples, config.batch_size) < 1:
        problems.append("records_per_category, mc_samples and batch_size must be positive")
    if not 0.0 < config.map_color_percentile <= 100.0:
        problems.append("map_color_percentile must be in (0, 100]")
    if problems:
        raise ValueError("Invalid explanation configuration: " + "; ".join(problems) + ".")
    return config


def _as_range(value: Any, name: str) -> tuple[float, float]:
    """Read a two-element increasing numeric range."""
    values = tuple(float(item) for item in value)
    if len(values) != 2 or not values[0] < values[1]:
        raise ValueError(f"'{name}' must be a list [low, high] with low < high.")
    return values


def _build_learning_curve_config(section: Mapping[str, Any], project_root: Path) -> LearningCurveConfig:
    """Build and validate the ``learning_curve`` section.

    Args:
        section: Parsed ``learning_curve`` mapping.
        project_root: Base directory for relative paths.

    Returns:
        Validated LearningCurveConfig.
    """
    context = "learning_curve"
    tolerance = _require(section, "loss_tolerance", context)
    config = LearningCurveConfig(
        training_shares=tuple(float(value) for value in _require(section, "training_shares", context)),
        fold_candidates=tuple(int(value) for value in _require(section, "fold_candidates", context)),
        subsample_seed=int(_require(section, "subsample_seed", context)),
        repeat_seed_offset=int(_require(section, "repeat_seed_offset", context)),
        loss_tolerance=None if tolerance is None else float(tolerance),
        output_dir=_resolve_path(_require(section, "output_dir", context), project_root),
    )
    problems = []
    if len(config.training_shares) < 3 or not all(0.0 < share <= 1.0 for share in config.training_shares):
        problems.append("training_shares needs at least 3 values in (0, 1] (the power law has 3 parameters)")
    if 1.0 not in config.training_shares:
        problems.append("training_shares must include 1.0 (the whole training set)")
    if not config.fold_candidates or min(config.fold_candidates) < 2:
        problems.append("fold_candidates must be integers of at least 2")
    if config.repeat_seed_offset == 0:
        problems.append("repeat_seed_offset must differ from 0")
    if config.loss_tolerance is not None and config.loss_tolerance <= 0:
        problems.append("loss_tolerance must be positive or null")
    if problems:
        raise ValueError("Invalid learning_curve configuration: " + "; ".join(problems) + ".")
    return config


def _build_search_config(section: Mapping[str, Any], project_root: Path) -> SearchConfig:
    """Build and validate the ``search`` section.

    Args:
        section: Parsed ``search`` mapping.
        project_root: Base directory for relative paths.

    Returns:
        Validated SearchConfig.
    """
    context = "search"
    space = _require(section, "space", context)
    pruner = _require(section, "pruner", context)
    config = SearchConfig(
        study_name=str(_require(section, "study_name", context)),
        n_trials=int(_require(section, "n_trials", context)),
        cross_validation_folds=int(_require(section, "cross_validation_folds", context)),
        save_fold_predictions=bool(_require(section, "save_fold_predictions", context)),
        enqueue_baseline=bool(_require(section, "enqueue_baseline", context)),
        learning_rate_range=_as_range(_require(space, "learning_rate", f"{context}.space"), "learning_rate"),
        conv_dropout_choices=tuple(float(value) for value in _require(space, "conv_dropout", f"{context}.space")),
        recurrent_dropout_range=_as_range(_require(space, "recurrent_dropout", f"{context}.space"), "recurrent_dropout"),
        head_dropout_range=_as_range(_require(space, "head_dropout", f"{context}.space"), "head_dropout"),
        residual_dropout_options=tuple(bool(value) for value in _require(space, "residual_dropout", f"{context}.space")),
        conv_filters_choices=tuple(
            _as_int_tuple(value, f"{context}.space.conv_filters") for value in _require(space, "conv_filters", f"{context}.space")
        ),
        recurrent_units_choices=tuple(int(value) for value in _require(space, "recurrent_units", f"{context}.space")),
        pruner_startup_trials=int(_require(pruner, "startup_trials", f"{context}.pruner")),
        pruner_warmup_epochs=int(_require(pruner, "warmup_epochs", f"{context}.pruner")),
        sampler_seed=int(_require(section, "sampler_seed", context)),
        heartbeat_interval_s=int(_require(section, "heartbeat_interval_s", context)),
        grace_period_s=int(_require(section, "grace_period_s", context)),
        max_retries=int(_require(section, "max_retries", context)),
        search_dir=_resolve_path(_require(section, "search_dir", context), project_root),
    )
    problems = []
    if config.n_trials < 1 or config.max_retries < 0:
        problems.append("n_trials must be positive and max_retries non-negative")
    if config.cross_validation_folds < 1:
        problems.append("cross_validation_folds must be at least 1 (1 = the saved split)")
    if config.learning_rate_range[0] <= 0:
        problems.append("learning_rate bounds must be positive")
    rates = (*config.conv_dropout_choices, *config.recurrent_dropout_range, *config.head_dropout_range)
    if not all(0.0 <= rate < 1.0 for rate in rates):
        problems.append("dropout rates must be in [0, 1)")
    if not (config.conv_dropout_choices and config.residual_dropout_options and config.conv_filters_choices
            and config.recurrent_units_choices):
        problems.append("every list of choices must be non-empty")
    if min(config.pruner_startup_trials, config.pruner_warmup_epochs) < 0:
        problems.append("pruner settings must be non-negative")
    if not 0 < config.heartbeat_interval_s < config.grace_period_s:
        problems.append("heartbeat_interval_s must be positive and smaller than grace_period_s")
    if problems:
        raise ValueError("Invalid search configuration: " + "; ".join(problems) + ".")
    return config


def _build_output_config(section: Mapping[str, Any], project_root: Path) -> OutputConfig:
    """Build the ``output`` section.

    Args:
        section: Parsed ``output`` mapping.
        project_root: Base directory for relative paths.

    Returns:
        OutputConfig with absolute paths.
    """
    return OutputConfig(
        figures_dir=_resolve_path(_require(section, "figures_dir", "output"), project_root),
        tables_dir=_resolve_path(_require(section, "tables_dir", "output"), project_root),
    )


def load_config(config_path: str | Path, project_root: str | Path | None = None) -> ProjectConfig:
    """Read a YAML configuration file and return a validated ProjectConfig.

    Args:
        config_path: Path to the YAML file.
        project_root: Base directory for relative paths. Defaults to the parent
            of the directory that contains the configuration file.

    Returns:
        ProjectConfig.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        KeyError, TypeError, ValueError: If entries are missing or invalid.
    """
    config_path = Path(config_path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    root = Path(project_root).expanduser().resolve() if project_root else config_path.parent.parent

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, Mapping):
        raise TypeError(f"Configuration file {config_path} must contain a mapping.")

    data = _build_data_config(_require(raw, "data", "root"), root)
    config = ProjectConfig(
        data=data,
        columns=_build_columns_config(_require(raw, "columns", "root")),
        exploration=_build_exploration_config(_require(raw, "exploration", "root")),
        waveforms=_build_waveform_config(_require(raw, "waveforms", "root"), root),
        preprocessing=_build_preprocessing_config(_require(raw, "preprocessing", "root"), root, data.waveform_length_s),
        split=_build_split_config(_require(raw, "split", "root"), root),
        model=_build_model_config(_require(raw, "model", "root"), root),
        training=_build_training_config(_require(raw, "training", "root"), root),
        evaluation=_build_evaluation_config(_require(raw, "evaluation", "root")),
        explanation=_build_explanation_config(_require(raw, "explanation", "root")),
        search=_build_search_config(_require(raw, "search", "root"), root),
        learning_curve=_build_learning_curve_config(_require(raw, "learning_curve", "root"), root),
        output=_build_output_config(_require(raw, "output", "root"), root),
    )
    if config.training.representation == OBSPY_REPRESENTATION and config.preprocessing.obspy_spectrogram is None:
        raise ValueError(f"training.representation '{OBSPY_REPRESENTATION}' needs the "
                         "preprocessing.obspy_spectrogram section.")
    return config


def ensure_output_dirs(output: OutputConfig) -> None:
    """Create the output directories if they do not exist.

    Args:
        output: Output configuration.
    """
    output.figures_dir.mkdir(parents=True, exist_ok=True)
    output.tables_dir.mkdir(parents=True, exist_ok=True)
