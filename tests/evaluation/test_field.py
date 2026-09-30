import numpy as np
import pandas as pd
import pytest

from drowsiness.evaluation.field import (
    alert_timing,
    scored_windows,
    segments,
    window_metrics,
)

NAN = np.nan


def run_frames():
    """10 fps, 60 frames.

    Segments: calibration (0-9), alert (10-29), drowsy (30-49), recovery (50-59).

    Scores at frames 19, 29, 39, 49, 59 (2 s windows = 20 frames). The device
    warns from frame 35 to 52 (drowsy detected 0.5 s in, alert lingers 0.3 s).
    """
    n = 60
    segment = (
        ["calibration"] * 10 + ["alert"] * 20 + ["drowsy"] * 20 + ["recovery"] * 10
    )
    truth = [0] * 30 + [1] * 20 + [0] * 10
    score = [NAN] * n
    for i, s in zip((19, 29, 39, 49, 59), (0.1, 0.2, 0.6, 0.9, 0.7), strict=True):
        score[i] = s
    level = ["NONE"] * n
    for i in range(35, 53):
        level[i] = "WARNING"
    return pd.DataFrame(
        {
            "t_ms": np.arange(n) * 100,
            "phase": ["calibrating"] * 10 + ["running"] * 50,
            "segment": segment,
            "truth_label": truth,
            "score": score,
            "level": level,
        }
    )


def test_scored_windows_get_majority_truth_labels():
    windows = scored_windows(run_frames(), window_frames=20, label_min_fraction=0.5)
    # window ending at 39 covers 20-39: 10 alert + 10 drowsy frames -> 0.5 -> drowsy
    assert windows["drowsy_fraction"].tolist() == [0.0, 0.0, 0.5, 1.0, 0.5]
    assert windows["label"].tolist() == [0, 0, 1, 1, 1]
    assert windows["t_s"].tolist() == [1.9, 2.9, 3.9, 4.9, 5.9]


def test_window_metrics_hand_checked():
    windows = scored_windows(run_frames(), window_frames=20, label_min_fraction=0.5)
    report = window_metrics(windows, threshold=0.5)
    # scores 0.1 0.2 0.6 0.9 0.7 vs labels 0 0 1 1 1 -> all correct
    assert report["accuracy"] == 1.0 and report["n"] == 5


def test_unlabeled_run_has_no_window_metrics():
    frames = run_frames().assign(truth_label=NAN)
    windows = scored_windows(frames, 20, 0.5)
    assert windows["label"].isna().all()
    assert window_metrics(windows, 0.5) == {}


def test_segments():
    names = [(s["segment"], s["start"], s["stop"]) for s in segments(run_frames())]
    assert names == [
        ("calibration", 0, 10),
        ("alert", 10, 30),
        ("drowsy", 30, 50),
        ("recovery", 50, 60),
    ]


def test_alert_timing_hand_checked():
    timing = alert_timing(run_frames())
    assert timing["drowsy_segments"] == 1 and timing["detected_segments"] == 1
    assert timing["mean_detection_delay_s"] == pytest.approx(0.5)  # 3.0 s -> 3.5 s
    # alert segments (running frames only): 10-29 and 50-59. Frames 50-52 warn:
    # 3 frames x 0.1 s = 0.3 s, one onset.
    assert timing["false_alert_s"] == pytest.approx(0.3)
    assert timing["false_alert_onsets"] == 1
    assert timing["alert_segment_s"] == pytest.approx(1.9 + 0.9)


def test_missed_drowsy_segment():
    frames = run_frames().assign(level="NONE")
    timing = alert_timing(frames)
    assert timing["detected_segments"] == 0
    assert timing["mean_detection_delay_s"] is None
    assert timing["detections"][0]["detected"] is False
