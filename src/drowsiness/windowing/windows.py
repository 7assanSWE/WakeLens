"""Fixed-length sliding windows over calibrated per-frame feature streams.

A window is the unit the models classify. Each carries its raw per-frame
slice, summary statistics over it, its subject and session IDs, and the
session's condition tags (day/night, glasses, ...).

Input streams are Phase 2 per-frame streams normalized by Phase 3
(``ear_norm``, ``mar_delta`` columns), with ``NaN`` meaning no measurement.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from drowsiness.features.temporal import blink_rate, perclos

STAT_NAMES: tuple[str, ...] = (
    "ear_norm_mean",
    "ear_norm_std",
    "ear_norm_min",
    "ear_norm_max",
    "mar_delta_mean",
    "mar_delta_std",
    "mar_delta_min",
    "mar_delta_max",
    "perclos",
    "max_closure_s",
    "blink_rate",
    "yaw_mean",
    "yaw_var",
    "pitch_mean",
    "pitch_var",
    "roll_mean",
    "roll_var",
    "valid_fraction",
    "held_fraction",
)


def _describe(values: np.ndarray, prefix: str) -> dict[str, float]:
    valid = values[~np.isnan(values)]
    if valid.size == 0:
        return {f"{prefix}_{s}": np.nan for s in ("mean", "std", "min", "max")}
    return {
        f"{prefix}_mean": float(valid.mean()),
        f"{prefix}_std": float(valid.std()),
        f"{prefix}_min": float(valid.min()),
        f"{prefix}_max": float(valid.max()),
    }


def _mean_var(values: np.ndarray, prefix: str) -> dict[str, float]:
    valid = values[~np.isnan(values)]
    if valid.size == 0:
        return {f"{prefix}_mean": np.nan, f"{prefix}_var": np.nan}
    return {f"{prefix}_mean": float(valid.mean()), f"{prefix}_var": float(valid.var())}


def window_stats(
    frames: pd.DataFrame, *, closed_threshold: float, max_blink_s: float
) -> dict[str, float]:
    """Summary statistics over one window's frames.

    Statistics ignore frames without a measurement. If no frame in the window
    has a measurement, every statistic except the two fractions is ``NaN``.
    Standard deviations and variances are population (``ddof=0``) values.

    Args:
        frames: The window's rows: ``timestamp_ms``, ``face_detected``,
            ``held``, ``ear_norm``, ``mar_delta``, ``yaw``, ``pitch``, ``roll``
            and ``closure_norm_s`` (running closure over the whole session).
        closed_threshold: ``ear_norm`` below this counts as closed.
        max_blink_s: Longest closure counted as a blink.

    Returns:
        A dict keyed by :data:`STAT_NAMES`.

    Raises:
        ValueError: If ``frames`` is empty.
    """
    if frames.empty:
        raise ValueError("Cannot summarize an empty window")
    ear = frames["ear_norm"].to_numpy(dtype=np.float64)
    t = frames["timestamp_ms"].to_numpy()
    measured = ~np.isnan(ear)

    stats: dict[str, float] = {}
    stats.update(_describe(ear, "ear_norm"))
    stats.update(_describe(frames["mar_delta"].to_numpy(dtype=np.float64), "mar_delta"))
    if measured.any():
        stats["perclos"] = perclos(ear, closed_threshold)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            stats["max_closure_s"] = float(np.nanmax(frames["closure_norm_s"]))
        stats["blink_rate"] = (
            blink_rate(ear, t, closed_threshold, max_blink_s) if len(t) > 1 else np.nan
        )
    else:
        stats["perclos"] = stats["max_closure_s"] = stats["blink_rate"] = np.nan
    for angle in ("yaw", "pitch", "roll"):
        stats.update(_mean_var(frames[angle].to_numpy(dtype=np.float64), angle))
    stats["valid_fraction"] = float(measured.mean())
    stats["held_fraction"] = float(frames["held"].to_numpy(dtype=bool).mean())
    return {name: stats[name] for name in STAT_NAMES}


@dataclass(frozen=True)
class Window:
    """One fixed-length window of a session.

    Attributes:
        subject_id: Subject the session belongs to.
        session_id: Session (recording) the window comes from.
        window_index: Position of the window within its session.
        start_frame: First frame index (inclusive).
        stop_frame: Last frame index + 1 (exclusive).
        start_ms: Timestamp of the first frame.
        end_ms: Timestamp just past the last frame (``stop_frame`` at the
            session's fps).
        frames: The raw per-frame slice.
        stats: Summary statistics (:data:`STAT_NAMES`).
        conditions: Session condition tags, e.g. ``{"lighting": "night"}``.
        label: Window label (1 drowsy, 0 alert) or None if unlabeled.
        label_fraction: Fraction of labeled frames marked drowsy (NaN if none).
    """

    subject_id: str
    session_id: str
    window_index: int
    start_frame: int
    stop_frame: int
    start_ms: int
    end_ms: int
    frames: pd.DataFrame
    stats: dict[str, float]
    conditions: dict[str, str]
    label: int | None
    label_fraction: float
