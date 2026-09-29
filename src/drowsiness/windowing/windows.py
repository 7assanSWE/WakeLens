"""Fixed-length sliding windows over calibrated per-frame feature streams.

A window is the unit the models classify. Each carries its raw per-frame
slice, summary statistics over it, its subject and session IDs, and the
session's condition tags (day/night, glasses, ...).

Input streams are Phase 2 per-frame streams normalized by Phase 3
(``ear_norm``, ``mar_delta`` columns), with ``NaN`` meaning no measurement.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from drowsiness.features.temporal import blink_rate, closure_duration, perclos
from drowsiness.landmarks.video import frame_timestamp_ms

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


def window_count(n_frames: int, window_frames: int, step_frames: int) -> int:
    """Number of full windows that fit in ``n_frames``.

    ``floor((n_frames - window_frames) / step_frames) + 1``, or 0 when the
    stream is shorter than one window. Partial windows are never produced.
    """
    if n_frames < window_frames:
        return 0
    return (n_frames - window_frames) // step_frames + 1


def _to_frames(seconds: float, fps: float, name: str, minimum: int) -> int:
    frames = round(seconds * fps)
    if frames < minimum:
        raise ValueError(
            f"{name}={seconds} s at {fps} fps is {frames} frames; need >= {minimum}"
        )
    return frames


def _session_conditions(
    session: pd.DataFrame, condition_columns: Sequence[str], where: str
) -> dict[str, str]:
    conditions = {}
    for column in condition_columns:
        values = session[column].unique()
        if len(values) != 1:
            raise ValueError(
                f"Condition {column!r} must be constant within {where}, "
                f"got {list(values)}"
            )
        conditions[column] = str(values[0])
    return conditions


def _window_label(labels: np.ndarray, min_fraction: float) -> tuple[int | None, float]:
    labeled = labels[~np.isnan(labels)]
    if labeled.size == 0:
        return None, np.nan
    fraction = float(labeled.mean())
    return int(fraction >= min_fraction), fraction


def make_windows(
    feature_stream: pd.DataFrame,
    window_s: float,
    step_s: float,
    *,
    fps: float,
    closed_threshold: float,
    max_blink_s: float,
    start_s: float = 0.0,
    condition_columns: Sequence[str] = (),
    label_min_fraction: float = 0.5,
) -> list[Window]:
    """Cut a calibrated feature stream into fixed-length windows.

    The stream may hold several sessions (``subject_id`` + ``session_id``
    columns); each is windowed independently, so no window ever spans two
    recordings. Window length and step are converted to whole frames at
    ``fps``; only full windows are produced.

    If the stream has a ``label`` column (1 drowsy, 0 alert, ``NaN``
    unlabeled), each window is labeled drowsy when at least
    ``label_min_fraction`` of its labeled frames are drowsy.

    Args:
        feature_stream: Calibrated per-frame stream(s); frame indices must be
            contiguous from 0 within each session.
        window_s: Window length in seconds (from ``windowing.window_s``).
        step_s: Step between window starts in seconds (``windowing.step_s``).
        fps: Frame rate of every session in the stream.
        closed_threshold: ``ear_norm`` below this counts as closed.
        max_blink_s: Longest closure counted as a blink.
        start_s: Skip this many seconds at the start of each session (e.g. the
            calibration period).
        condition_columns: Session-level tag columns copied into
            ``Window.conditions``; each must be constant within a session.
        label_min_fraction: Drowsy-frame fraction needed for a drowsy label.

    Returns:
        Windows ordered by session (order of first appearance), then time.

    Raises:
        ValueError: On a too-short window or step, a session with missing or
            unordered frames, or a condition that varies within a session.
    """
    window_frames = _to_frames(window_s, fps, "window_s", minimum=2)
    step_frames = _to_frames(step_s, fps, "step_s", minimum=1)
    offset = round(start_s * fps)

    windows: list[Window] = []
    groups = feature_stream.groupby(["subject_id", "session_id"], sort=False)
    for (subject_id, session_id), session in groups:
        where = f"session {subject_id}/{session_id}"
        index = session["frame_index"].to_numpy()
        if not np.array_equal(index, np.arange(len(session))):
            raise ValueError(f"Frames of {where} must be contiguous from 0, in order")
        conditions = _session_conditions(session, condition_columns, where)

        session = session.reset_index(drop=True).assign(
            closure_norm_s=closure_duration(
                session["ear_norm"].to_numpy(dtype=np.float64),
                session["timestamp_ms"].to_numpy(),
                closed_threshold,
            )
        )
        has_labels = "label" in session.columns
        n_windows = window_count(len(session) - offset, window_frames, step_frames)
        for k in range(n_windows):
            start = offset + k * step_frames
            stop = start + window_frames
            frames = session.iloc[start:stop]
            label, label_fraction = (
                _window_label(
                    frames["label"].to_numpy(dtype=np.float64), label_min_fraction
                )
                if has_labels
                else (None, np.nan)
            )
            windows.append(
                Window(
                    subject_id=str(subject_id),
                    session_id=str(session_id),
                    window_index=k,
                    start_frame=start,
                    stop_frame=stop,
                    start_ms=int(frames["timestamp_ms"].iloc[0]),
                    end_ms=frame_timestamp_ms(stop, fps),
                    frames=frames,
                    stats=window_stats(
                        frames,
                        closed_threshold=closed_threshold,
                        max_blink_s=max_blink_s,
                    ),
                    conditions=conditions,
                    label=label,
                    label_fraction=label_fraction,
                )
            )
    return windows


WINDOW_ID_COLUMNS: tuple[str, ...] = (
    "subject_id",
    "session_id",
    "window_index",
    "start_frame",
    "stop_frame",
    "start_ms",
    "end_ms",
)


def windows_to_table(windows: Sequence[Window]) -> pd.DataFrame:
    """Flatten windows into one row each: IDs, condition tags, stats, label.

    Raw frame slices are not included; they can be rebuilt from the session's
    feature table with ``start_frame``/``stop_frame``. ``label`` is a nullable
    integer column (``<NA>`` for unlabeled windows).

    Raises:
        ValueError: If a condition tag name collides with another column.
    """
    rows = []
    for w in windows:
        clash = set(w.conditions) & (
            set(WINDOW_ID_COLUMNS) | set(STAT_NAMES) | {"label", "label_fraction"}
        )
        if clash:
            raise ValueError(f"Condition names clash with window columns: {clash}")
        rows.append(
            {
                "subject_id": w.subject_id,
                "session_id": w.session_id,
                "window_index": w.window_index,
                "start_frame": w.start_frame,
                "stop_frame": w.stop_frame,
                "start_ms": w.start_ms,
                "end_ms": w.end_ms,
                **w.conditions,
                **w.stats,
                "label": w.label,
                "label_fraction": w.label_fraction,
            }
        )
    columns = [*WINDOW_ID_COLUMNS, *STAT_NAMES, "label", "label_fraction"]
    table = pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)
    table["label"] = table["label"].astype("Int64")
    return table
