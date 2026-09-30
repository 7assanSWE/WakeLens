"""Scoring live runs that carry per-frame ground truth (Phase 12 field tests).

A field-test run logs, per frame, the protocol ``segment`` the subject was
asked to act out and its ``truth_label`` (1 drowsy, 0 alert) next to what the
device did (``score`` when a window was scored, alert ``level``). From that:

- window metrics: each scored window is labeled by the majority of its
  frames' truth labels and evaluated with the same ``full_report`` as the
  offline pipeline, so field and offline numbers are comparable;
- alert timing: for each drowsy segment, the delay from its start to the
  first alert (WARNING or ALARM), or a miss; and for alert segments, how long
  and how often the device alerted anyway (false alerts).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from drowsiness.evaluation.metrics import full_report

RUNNING = "running"


def scored_windows(
    frames: pd.DataFrame, window_frames: int, label_min_fraction: float
) -> pd.DataFrame:
    """One row per scored window: end time, score, and its truth label.

    Args:
        frames: A run's ``frames.csv`` with ``score`` and ``truth_label``.
        window_frames: Frames per window (``window_s * fps``).
        label_min_fraction: Drowsy-frame fraction that makes a window drowsy.

    Returns:
        Columns ``t_s``, ``score``, ``drowsy_fraction``, ``label`` (NaN when
        the window's frames carry no truth).
    """
    rows = []
    truth = frames["truth_label"].to_numpy(dtype=np.float64)
    for position in np.flatnonzero(frames["score"].notna().to_numpy()):
        window = truth[max(0, position - window_frames + 1) : position + 1]
        labeled = window[~np.isnan(window)]
        fraction = float(labeled.mean()) if labeled.size else np.nan
        rows.append(
            {
                "t_s": frames["t_ms"].iloc[position] / 1000.0,
                "score": float(frames["score"].iloc[position]),
                "drowsy_fraction": fraction,
                "label": (
                    np.nan
                    if np.isnan(fraction)
                    else float(fraction >= label_min_fraction)
                ),
            }
        )
    return pd.DataFrame(rows, columns=["t_s", "score", "drowsy_fraction", "label"])


def window_metrics(windows: pd.DataFrame, threshold: float) -> dict[str, Any]:
    """``full_report`` over the labeled windows (empty dict if none)."""
    labeled = windows.dropna(subset=["label"])
    if labeled.empty:
        return {}
    return full_report(
        labeled["label"].astype(int).to_numpy(),
        labeled["score"].to_numpy(),
        threshold,
    )


def segments(frames: pd.DataFrame) -> list[dict[str, Any]]:
    """Consecutive runs of the same protocol segment: name, label, time span."""
    result: list[dict[str, Any]] = []
    names = frames["segment"].fillna("").to_numpy()
    start = 0
    for i in range(1, len(frames) + 1):
        if i == len(frames) or names[i] != names[start]:
            if names[start]:
                result.append(
                    {
                        "segment": names[start],
                        "label": frames["truth_label"].iloc[start],
                        "start": start,
                        "stop": i,
                        "start_s": frames["t_ms"].iloc[start] / 1000.0,
                        "end_s": frames["t_ms"].iloc[i - 1] / 1000.0,
                    }
                )
            start = i
    return result


def alert_timing(frames: pd.DataFrame) -> dict[str, Any]:
    """Detection delays in drowsy segments and false alerts in alert segments.

    Only frames in the running phase count (no alerts exist before
    calibration ends). A drowsy segment is *detected* if the level is WARNING
    or higher on any of its running frames; its delay runs from its first
    running frame to that frame.
    """
    alerting = (frames["level"] != "NONE").to_numpy()
    running = (frames["phase"] == RUNNING).to_numpy()
    t_s = frames["t_ms"].to_numpy() / 1000.0
    detections, false_alert_s, false_alert_onsets, alert_segment_s = [], 0.0, 0, 0.0
    for seg in segments(frames):
        idx = np.arange(seg["start"], seg["stop"])
        idx = idx[running[idx]]
        if idx.size == 0:
            continue
        if seg["label"] == 1:
            hits = idx[alerting[idx]]
            detections.append(
                {
                    "segment": seg["segment"],
                    "detected": bool(hits.size),
                    "delay_s": float(t_s[hits[0]] - t_s[idx[0]]) if hits.size else None,
                }
            )
        elif seg["label"] == 0:
            span = float(t_s[idx[-1]] - t_s[idx[0]]) if idx.size > 1 else 0.0
            alert_segment_s += span
            frame_s = span / (idx.size - 1) if idx.size > 1 else 0.0
            false_alert_s += float(alerting[idx].sum()) * frame_s
            previous = np.concatenate([[False], alerting[idx][:-1]])
            false_alert_onsets += int(np.sum(alerting[idx] & ~previous))
    delays = [d["delay_s"] for d in detections if d["detected"]]
    return {
        "drowsy_segments": len(detections),
        "detected_segments": sum(d["detected"] for d in detections),
        "mean_detection_delay_s": float(np.mean(delays)) if delays else None,
        "detections": detections,
        "alert_segment_s": alert_segment_s,
        "false_alert_s": false_alert_s,
        "false_alert_onsets": false_alert_onsets,
    }
