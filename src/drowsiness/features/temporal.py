"""Temporal eye features over a per-frame EAR stream.

Conventions shared by every function here:

- ``ear`` is a 1-D float array, one value per frame. ``NaN`` means "no
  measurement" (face not detected and not filled by the gap policy); it is
  never treated as open or closed.
- An eye is *closed* on a frame when ``ear < closed_threshold``.
- ``timestamps_ms`` is a strictly increasing 1-D array aligned with ``ear``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClosedRun:
    """A maximal run of consecutive closed frames.

    Attributes:
        start: Index of the first closed frame.
        stop: Index one past the last closed frame.
        reopened: True if the frame right after the run is a valid open frame,
            i.e. the eye was actually seen reopening (not cut off by a missing
            measurement or the end of the stream).
    """

    start: int
    stop: int
    reopened: bool


def _check_ear(ear: np.ndarray) -> np.ndarray:
    ear = np.asarray(ear, dtype=np.float64)
    if ear.ndim != 1 or ear.size == 0:
        raise ValueError(f"EAR stream must be a non-empty 1-D array, got {ear.shape}")
    return ear


def _check_timestamps(ear: np.ndarray, timestamps_ms: np.ndarray) -> np.ndarray:
    timestamps_ms = np.asarray(timestamps_ms, dtype=np.float64)
    if timestamps_ms.shape != ear.shape:
        raise ValueError(
            f"timestamps shape {timestamps_ms.shape} != EAR shape {ear.shape}"
        )
    if np.any(np.diff(timestamps_ms) <= 0):
        raise ValueError("timestamps_ms must be strictly increasing")
    return timestamps_ms


def closed_runs(ear: np.ndarray, closed_threshold: float) -> list[ClosedRun]:
    """Find every maximal run of consecutive closed frames.

    Args:
        ear: Per-frame EAR (``NaN`` = no measurement).
        closed_threshold: EAR below this counts as closed.
    """
    ear = _check_ear(ear)
    closed = ear < closed_threshold  # NaN compares False
    runs = []
    i = 0
    while i < ear.size:
        if not closed[i]:
            i += 1
            continue
        start = i
        while i < ear.size and closed[i]:
            i += 1
        reopened = i < ear.size and not np.isnan(ear[i])
        runs.append(ClosedRun(start=start, stop=i, reopened=reopened))
    return runs


def perclos(ear: np.ndarray, closed_threshold: float) -> float:
    """PERCLOS: fraction of measured frames in which the eye is closed.

    Frames without a measurement (``NaN``) are excluded from both numerator
    and denominator.

    Args:
        ear: Per-frame EAR over the window of interest.
        closed_threshold: EAR below this counts as closed.

    Raises:
        ValueError: If no frame in ``ear`` has a measurement.
    """
    ear = _check_ear(ear)
    valid = ~np.isnan(ear)
    if not valid.any():
        raise ValueError("PERCLOS undefined: no measured frames in window")
    return float(np.count_nonzero(ear[valid] < closed_threshold) / valid.sum())


def closure_duration(
    ear: np.ndarray, timestamps_ms: np.ndarray, closed_threshold: float
) -> np.ndarray:
    """Running eye-closure duration per frame, in seconds.

    For each frame: ``0`` if the eye is open, the time elapsed since the first
    frame of the current closed run if it is closed (so a single closed frame
    is ``0``), and ``NaN`` if there is no measurement. A missing measurement
    ends the run: closure is only accumulated while it is actually observed.

    Args:
        ear: Per-frame EAR.
        timestamps_ms: Frame timestamps.
        closed_threshold: EAR below this counts as closed.

    Returns:
        Float array aligned with ``ear``.
    """
    ear = _check_ear(ear)
    t = _check_timestamps(ear, timestamps_ms)
    out = np.where(np.isnan(ear), np.nan, 0.0)
    for run in closed_runs(ear, closed_threshold):
        out[run.start : run.stop] = (t[run.start : run.stop] - t[run.start]) / 1000.0
    return out


def blink_rate(
    ear: np.ndarray,
    timestamps_ms: np.ndarray,
    closed_threshold: float,
    max_blink_s: float,
) -> float:
    """Blinks per minute.

    A blink is a closed run that is seen reopening and whose duration (first
    to last closed frame) is at most ``max_blink_s``; longer closures are
    microsleeps, not blinks. Runs cut off by a missing measurement or by the
    end of the stream are not counted, since the reopening was not observed.
    The rate is normalized by the full time span of the stream.

    Args:
        ear: Per-frame EAR.
        timestamps_ms: Frame timestamps.
        closed_threshold: EAR below this counts as closed.
        max_blink_s: Longest closure still counted as a blink.

    Raises:
        ValueError: If the stream spans zero time (a single frame).
    """
    ear = _check_ear(ear)
    t = _check_timestamps(ear, timestamps_ms)
    span_min = (t[-1] - t[0]) / 60_000.0
    if span_min <= 0:
        raise ValueError("Blink rate undefined for a stream spanning zero time")
    blinks = sum(
        1
        for run in closed_runs(ear, closed_threshold)
        if run.reopened and (t[run.stop - 1] - t[run.start]) / 1000.0 <= max_blink_s
    )
    return blinks / span_min
