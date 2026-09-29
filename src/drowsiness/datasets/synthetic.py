"""Synthetic per-frame feature streams for exercising the pipeline without video.

**Not a substitute for real data.** Numbers from models trained on this data
say nothing about real-world accuracy; the generator exists so the Phase 2 to
Phase 6 pipeline (calibration, windowing, splitting, training, reporting) can
run end to end and integration bugs surface early.

Each subject has their own baseline EAR (so calibration matters). A session
starts with an alert period at least as long as calibration; in a drowsy
session the driver then becomes drowsy:

- alert: EAR near baseline, ~15 blinks/min of 100-300 ms;
- drowsy: drooping lids (EAR ~80% of baseline), slower but longer blinks,
  microsleeps (1-3 s closures), yawns (MAR up for 3-6 s), and head nods
  (pitch dips of 15-25 degrees).

Random face dropouts are added in both states (rarer during calibration,
when the driver is told to look ahead) and filled by the real Phase 2 gap
policy, so the output has exactly the Phase 2 columns.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from drowsiness.features.stream import eye_states, handle_gap
from drowsiness.features.temporal import closure_duration
from drowsiness.landmarks.video import frame_timestamp_ms


@dataclass(frozen=True)
class SyntheticSession:
    """One generated session.

    Attributes:
        subject_id: Subject ID.
        session_id: Session ID.
        fps: Frame rate.
        stream: Phase 2 per-frame feature table.
        labels: Label intervals (``labels.csv`` rows) for this session.
        conditions: Condition tags, e.g. ``{"lighting": "night"}``.
    """

    subject_id: str
    session_id: str
    fps: float
    stream: pd.DataFrame
    labels: pd.DataFrame
    conditions: dict[str, str] = field(default_factory=dict)


def _events(
    rng: np.random.Generator, start_s: float, end_s: float, rate_per_min: float
) -> np.ndarray:
    """Event start times from a Poisson process with the given rate."""
    count = rng.poisson(rate_per_min * (end_s - start_s) / 60.0)
    return np.sort(rng.uniform(start_s, end_s, count))


def _apply(
    values: np.ndarray,
    t_s: np.ndarray,
    starts: np.ndarray,
    durations: np.ndarray,
    new: float,
) -> None:
    for start, duration in zip(starts, durations, strict=True):
        values[(t_s >= start) & (t_s < start + duration)] = new


def generate_session(
    rng: np.random.Generator,
    subject_id: str,
    session_id: str,
    *,
    baseline_ear: float,
    duration_s: float,
    fps: float,
    drowsy_from_s: float | None,
    lighting: str = "day",
    calibration_s: float = 30.0,
    max_gap_frames: int = 15,
    closed_threshold: float = 0.2,
) -> SyntheticSession:
    """Generate one session's Phase 2 stream and labels.

    Args:
        rng: Random generator (determines everything).
        subject_id: Subject ID.
        session_id: Session ID.
        baseline_ear: The subject's open-eye EAR.
        duration_s: Session length.
        fps: Frame rate.
        drowsy_from_s: When drowsiness starts, or None for an alert session.
        lighting: ``"day"`` or ``"night"`` (night adds landmark noise and
            more face dropouts).
        calibration_s: Length of the cooperative calibration period, which
            gets only one dropout per minute on average.
        max_gap_frames: Gap-policy hold limit.
        closed_threshold: Raw EAR threshold for ``eye_state``.
    """
    n = round(duration_s * fps)
    t_ms = np.array([frame_timestamp_ms(i, fps) for i in range(n)])
    t_s = t_ms / 1000.0
    night = lighting == "night"
    drowsy_start = duration_s if drowsy_from_s is None else drowsy_from_s
    drowsy = t_s >= drowsy_start

    noise = 0.015 if night else 0.008
    ear = baseline_ear * np.where(drowsy, 0.8, 1.0) + rng.normal(0, noise, n)
    mar = 0.02 + np.abs(rng.normal(0, 0.005, n))
    pitch = 5.0 + rng.normal(0, 1.0, n)
    yaw = rng.normal(0, 2.0, n)
    roll = rng.normal(0, 1.0, n)

    alert_blinks = _events(rng, 0, drowsy_start, 15)
    _apply(ear, t_s, alert_blinks, rng.uniform(0.1, 0.3, len(alert_blinks)), 0.05)
    if drowsy_from_s is not None:
        blinks = _events(rng, drowsy_start, duration_s, 10)
        _apply(ear, t_s, blinks, rng.uniform(0.3, 0.8, len(blinks)), 0.05)
        sleeps = _events(rng, drowsy_start, duration_s, 2)
        _apply(ear, t_s, sleeps, rng.uniform(1.0, 3.0, len(sleeps)), 0.04)
        yawns = _events(rng, drowsy_start, duration_s, 1.5)
        _apply(mar, t_s, yawns, rng.uniform(3.0, 6.0, len(yawns)), 0.6)
        nods = _events(rng, drowsy_start, duration_s, 2)
        for start in nods:
            span = (t_s >= start) & (t_s < start + 1.5)
            pitch[span] += rng.uniform(15, 25)

    detected = np.ones(n, dtype=bool)
    dropouts = np.concatenate(
        [
            _events(rng, 0, calibration_s, 1),
            _events(rng, calibration_s, duration_s, 6 if night else 2),
        ]
    )
    for start in dropouts:
        detected[(t_s >= start) & (t_s < start + rng.uniform(0.1, 2.0))] = False

    ear_left = ear + rng.normal(0, 0.003, n)
    ear_right = 2 * ear - ear_left
    stream = pd.DataFrame(
        {
            "frame_index": np.arange(n),
            "timestamp_ms": t_ms,
            "face_detected": detected,
            "ear_left": ear_left,
            "ear_right": ear_right,
            "ear": ear,
            "mar": mar,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
        }
    )
    feature_columns = ("ear_left", "ear_right", "ear", "mar", "yaw", "pitch", "roll")
    stream.loc[~detected, list(feature_columns)] = np.nan
    stream = handle_gap(stream, max_gap_frames, feature_columns).stream
    stream["eye_state"] = eye_states(stream["ear"].to_numpy(), closed_threshold)
    stream["closure_duration_s"] = closure_duration(
        stream["ear"].to_numpy(), t_ms, closed_threshold
    )

    end_ms = frame_timestamp_ms(n, fps)
    split_ms = frame_timestamp_ms(round(drowsy_start * fps), fps)
    rows = [(subject_id, session_id, 0, min(split_ms, end_ms), 0)]
    if drowsy_from_s is not None:
        rows.append((subject_id, session_id, split_ms, end_ms, 1))
    labels = pd.DataFrame(
        rows, columns=["subject_id", "session_id", "start_ms", "end_ms", "label"]
    )
    return SyntheticSession(
        subject_id, session_id, fps, stream, labels, {"lighting": lighting}
    )


def generate_dataset(
    n_subjects: int,
    *,
    seed: int,
    fps: float = 10.0,
    duration_s: float = 180.0,
    calibration_s: float = 30.0,
) -> list[SyntheticSession]:
    """Two sessions per subject: one alert, one turning drowsy after calibration.

    Drowsiness starts at a random time in the first half of the session's
    post-calibration period.

    Subjects alternate between day and night recordings.

    Raises:
        ValueError: If the session is too short to fit calibration plus a
            drowsy period.
    """
    if duration_s < 2 * calibration_s:
        raise ValueError(
            f"duration_s={duration_s} must be at least twice calibration_s"
        )
    rng = np.random.default_rng(seed)
    sessions = []
    for i in range(n_subjects):
        subject = f"syn{i:03d}"
        baseline = float(np.clip(rng.normal(0.29, 0.03), 0.2, 0.38))
        lighting = "night" if i % 2 else "day"
        # Onset falls in the first half of the post-calibration time.
        post = duration_s - calibration_s
        drowsy_from = float(rng.uniform(calibration_s, calibration_s + post / 2))
        for session, start in (("alert", None), ("drowsy", drowsy_from)):
            sessions.append(
                generate_session(
                    rng,
                    subject,
                    session,
                    baseline_ear=baseline,
                    duration_s=duration_s,
                    fps=fps,
                    drowsy_from_s=start,
                    lighting=lighting,
                    calibration_s=calibration_s,
                )
            )
    return sessions


def write_dataset(
    sessions: list[SyntheticSession], dataset_dir: Path, labels_dir: Path
) -> None:
    """Write sessions in the on-disk layout the pipeline scripts expect.

    ``<dataset_dir>/<subject>/<session>.features.parquet`` and
    ``<session>.meta.json`` (fps, decoded frames, ``synthetic: true``), plus
    ``<labels_dir>/labels.csv`` and ``<labels_dir>/sessions.csv``.
    """
    for s in sessions:
        folder = Path(dataset_dir) / s.subject_id
        folder.mkdir(parents=True, exist_ok=True)
        s.stream.to_parquet(folder / f"{s.session_id}.features.parquet", index=False)
        meta = {"fps": s.fps, "decoded_frames": len(s.stream), "synthetic": True}
        (folder / f"{s.session_id}.meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
    labels_dir = Path(labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([s.labels for s in sessions], ignore_index=True).to_csv(
        labels_dir / "labels.csv", index=False
    )
    pd.DataFrame(
        [
            {"subject_id": s.subject_id, "session_id": s.session_id, **s.conditions}
            for s in sessions
        ]
    ).to_csv(labels_dir / "sessions.csv", index=False)
