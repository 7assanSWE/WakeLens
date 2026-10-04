import math

import numpy as np

from drowsiness.deploy.alert import AlertLevel
from drowsiness.deploy.overlay import draw_landmarks, format_metrics
from drowsiness.deploy.pipeline import FrameResult
from drowsiness.landmarks.extractor import FrameLandmarks
from drowsiness.landmarks.indices import GROUPS, HEAD_POSE, LANDMARK_SUBSET


def face() -> FrameLandmarks:
    coords = {i: (50.0, 50.0) for i in LANDMARK_SUBSET}
    eye = [(0, 0), (4, -3), (12, -3), (16, 0), (12, 3), (4, 3)]
    for name, dx in (("right_eye", 20), ("left_eye", 60)):
        for i, (x, y) in zip(GROUPS[name], eye, strict=True):
            coords[i] = (x + dx, y + 30)
    for k, i in enumerate(HEAD_POSE):
        coords[i] = (10.0 + 15 * k, 80.0)
    points = np.array([(*coords[i], 0.0) for i in LANDMARK_SUBSET])
    return FrameLandmarks(0, 0, 100, 100, points, np.eye(4), None)


def test_draws_on_a_copy_at_landmark_positions():
    frame = np.zeros((100, 100, 3), np.uint8)
    view = draw_landmarks(frame, face())
    assert frame.sum() == 0  # original untouched
    # Upper-lid point p2 of the right eye (eye corners double as head-pose
    # points, so the fixture moved them).
    assert view[27, 24].any()
    assert view[80, 10].any()  # first head-pose point
    assert not view[5, 95].any()  # far from every landmark


def test_no_face_draws_nothing():
    frame = np.full((10, 10, 3), 7, np.uint8)
    np.testing.assert_array_equal(draw_landmarks(frame, None), frame)


def test_format_metrics_running_frame():
    result = FrameResult(120, 12_300, "running", True, ear_norm=0.95, closure_s=0.0)
    result.features = dict(
        ear_left=0.29, ear_right=0.31, ear=0.30, mar=0.02, yaw=-3.2, pitch=6.0, roll=1.4
    )
    result.perclos = 0.08
    result.level = AlertLevel.WARNING
    line = format_metrics(result, 0.61)
    assert "t=  12.3s running" in line
    assert "EAR L 0.29 R 0.31 mean 0.30 norm 0.95" in line
    assert "PERCLOS 0.08" in line and "closed 0.0s" in line and "MAR 0.02" in line
    assert "yaw -3 pitch 6 roll 1" in line
    assert line.endswith("score 0.61 | WARNING")


def test_format_metrics_missing_values_show_dashes():
    result = FrameResult(3, 100, "calibrating", False)
    result.features = dict.fromkeys(
        ("ear_left", "ear_right", "ear", "mar", "yaw", "pitch", "roll"), math.nan
    )
    line = format_metrics(result, None)
    assert "face=NO" in line and "norm   -  " in line and "score   -  " in line


def test_format_metrics_shows_calibration_progress():
    result = FrameResult(37, 3_700, "calibrating", True)
    result.calibration_elapsed_s, result.calibration_total_s = 3.7, 30.0
    assert "calibrating  3.7/30s face=yes" in format_metrics(result, None)
