"""Waveforms downloaded from the ESM event-data web service as in the script of Shalabi et al. (2026).

Their script downloads each record with ``download_h5`` (ESM ``eventdata`` service, converted
acceleration, ASDF file with auxiliary data) and reads it with ``read_h5``: first station of the file,
first trace of each of the first three waveform tags. This module repeats both steps and compares the
downloaded traces with the ESM25 traces of SeisBench used in this project:

- duration and sampling rate of each component;
- agreement of the samples, after resampling the ESM25 segment to the rate of the download and
  aligning the two by cross-correlation (absolute start times are not compared: ESM25 does not store
  them for every record);
- agreement of the images drawn from the two versions.

Reading the downloaded files needs ``pyasdf``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyasdf
from obspy import Stream, Trace
from scipy.signal import correlate

EVENTDATA_URL_FORMAT = (
    "https://esm-db.eu/esmws/eventdata/1/query?eventid={event}&network={network}&station={station}"
    "&location={location}&channel={channel}*&processing-type=CV&data-type=ACC&add-auxiliary-data=True"
)
N_COMPONENTS = 3


def eventdata_url(event: str, network: str, station: str, location: str, channel: str) -> str:
    """URL of the converted acceleration of one record, as built by ``download_h5`` of Shalabi et al.

    Args:
        event: ESM event identifier.
        network: Network code.
        station: Station code.
        location: Location code (empty string for none).
        channel: Band and instrument code (e.g. ``HN``); all its components are requested.

    Returns:
        Query URL of the ESM event-data web service.
    """
    return EVENTDATA_URL_FORMAT.format(event=event, network=network, station=station, location=location,
                                       channel=channel)


def read_eventdata(path: Path) -> Stream:
    """Read a downloaded ASDF file as ``read_h5`` of Shalabi et al.

    Args:
        path: ASDF file returned by the event-data service.

    Returns:
        Stream with the first trace of each of the first three waveform tags of the first station.

    Raises:
        ValueError: If the file holds no station or fewer than three waveform tags.
    """
    with pyasdf.ASDFDataSet(str(path), mode="r") as dataset:
        stations = dataset.waveforms.list()
        tags = list(dataset.waveform_tags)
        if not stations or len(tags) < N_COMPONENTS:
            raise ValueError(f"{path} holds {len(stations)} stations and {len(tags)} waveform tags.")
        station = dataset.waveforms[stations[0]]
        return Stream(traces=[station[tag][0].copy() for tag in tags[:N_COMPONENTS]])


def trace_with_orientation(stream: Stream, orientation: str) -> Trace:
    """Trace of a stream whose channel code ends with the orientation code.

    Args:
        stream: Downloaded stream.
        orientation: Orientation code (e.g. ``E``, ``N``, ``Z`` or ``1``).

    Returns:
        The matching trace.

    Raises:
        KeyError: If no trace or more than one trace has that orientation.
    """
    matches = [trace for trace in stream if trace.stats.channel.endswith(orientation)]
    if len(matches) != 1:
        raise KeyError(f"{len(matches)} traces with orientation {orientation!r} in "
                       f"{[trace.stats.channel for trace in stream]}.")
    return matches[0]


def aligned_overlap(reference: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Overlapping parts of two signals at the same rate, aligned by the lag of maximum cross-correlation.

    Args:
        reference: First signal.
        candidate: Second signal, at the same sampling rate.

    Returns:
        Tuple (reference part, candidate part, lag in samples of the candidate with respect to the reference).

    Raises:
        ValueError: If a signal is empty or has no variance.
    """
    if reference.size == 0 or candidate.size == 0 or reference.std() == 0 or candidate.std() == 0:
        raise ValueError("Both signals need samples and some variance.")
    centred_reference = reference - reference.mean()
    centred_candidate = candidate - candidate.mean()
    correlation = correlate(centred_reference, centred_candidate, mode="full", method="fft")
    lag = int(np.argmax(correlation)) - (candidate.size - 1)
    reference_start, candidate_start = max(lag, 0), max(-lag, 0)
    length = min(reference.size - reference_start, candidate.size - candidate_start)
    return (reference[reference_start:reference_start + length],
            candidate[candidate_start:candidate_start + length], lag)


def signal_agreement(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    """Agreement of two signals at the same rate, after alignment.

    Args:
        reference: First signal (ESM25 segment resampled to the rate of the download).
        candidate: Second signal (downloaded trace).

    Returns:
        Dictionary with the lag (samples), the overlap as a share of the longer signal, the Pearson
        correlation and the ratio of the standard deviations (candidate / reference) on the overlap.
    """
    first, second, lag = aligned_overlap(reference, candidate)
    return {
        "lag_samples": float(lag),
        "overlap_share": first.size / max(reference.size, candidate.size),
        "correlation": float(np.corrcoef(first, second)[0, 1]),
        "amplitude_ratio": float(second.std() / first.std()),
    }


def image_agreement(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    """Agreement of two images of the same shape.

    Args:
        reference: Stored image.
        candidate: Image drawn from the downloaded trace.

    Returns:
        Dictionary with the mean and largest absolute difference and the Pearson correlation of the pixels.
    """
    difference = np.abs(candidate.astype(np.float64) - reference.astype(np.float64))
    return {
        "image_mean_abs_difference": float(difference.mean()),
        "image_max_abs_difference": float(difference.max()),
        "image_correlation": float(np.corrcoef(reference.ravel(), candidate.ravel())[0, 1]),
    }
