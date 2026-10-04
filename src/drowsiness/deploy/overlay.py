"""Visual and text read-outs of one pipeline frame (for live testing).

:func:`draw_landmarks` marks the landmarks the features come from - eye
contours, the inner-lip contour, the head-pose points - on a copy of the
frame. :func:`format_metrics` turns a frame's values into one terminal line.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from drowsiness.deploy.pipeline import FrameResult
from drowsiness.landmarks.extractor import FrameLandmarks
from drowsiness.landmarks.indices import HEAD_POSE

EYE_COLOR = (80, 220, 80)  # BGR green
MOUTH_COLOR = (230, 200, 40)  # cyan-ish
POSE_COLOR = (40, 220, 240)  # yellow


def draw_landmarks(frame: np.ndarray, landmarks: FrameLandmarks | None) -> np.ndarray:
    """A copy of ``frame`` with eye/mouth contours and head-pose points drawn."""
    view = frame.copy()
    if landmarks is None:
        return view
    for group, color in (
        ("right_eye", EYE_COLOR),
        ("left_eye", EYE_COLOR),
        ("mouth", MOUTH_COLOR),
    ):
        points = np.round(landmarks.group(group)[:, :2]).astype(np.int32)
        cv2.polylines(view, [points], isClosed=True, color=color, thickness=1)
        for x, y in points:
            cv2.circle(view, (int(x), int(y)), 2, color, -1)
    for index in HEAD_POSE:
        x, y = np.round(landmarks.point(index)[:2]).astype(int)
        cv2.circle(view, (int(x), int(y)), 3, POSE_COLOR, -1)
    return view


def _num(value: float | None, digits: int = 2) -> str:
    if value is None or math.isnan(value):
        return "  -  "
    return f"{value:.{digits}f}"


def format_metrics(result: FrameResult, last_score: float | None) -> str:
    """One terminal line: time, phase, EAR, PERCLOS, closure, MAR, pose, score.

    While calibrating, the phase shows the progress (``calibrating 12.3/30s``).
    """
    f = result.features
    phase = result.phase[:11]
    if not math.isnan(result.calibration_elapsed_s):
        phase += (
            f" {result.calibration_elapsed_s:4.1f}/{result.calibration_total_s:.0f}s"
        )
    return (
        f"t={result.t_ms / 1000:6.1f}s {phase:11s} "
        f"face={'yes' if result.face else 'NO '} | "
        f"EAR L {_num(f.get('ear_left'))} R {_num(f.get('ear_right'))} "
        f"mean {_num(f.get('ear'))} norm {_num(result.ear_norm)} | "
        f"PERCLOS {_num(result.perclos)} | "
        f"closed {_num(result.closure_s, 1)}s | "
        f"MAR {_num(f.get('mar'))} | "
        f"yaw {_num(f.get('yaw'), 0)} pitch {_num(f.get('pitch'), 0)} "
        f"roll {_num(f.get('roll'), 0)} | "
        f"score {_num(last_score)} | {result.level.name}"
    )
