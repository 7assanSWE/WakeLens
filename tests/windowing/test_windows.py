import math

import numpy as np
import pandas as pd
import pytest

from drowsiness.windowing.windows import STAT_NAMES, window_stats

NAN = np.nan
THRESHOLD = 0.7  # ear_norm below this = closed
STAT_ARGS = dict(closed_threshold=THRESHOLD, max_blink_s=0.5)


def hand_window() -> pd.DataFrame:
    """10 frames at 10 fps: one 2-frame blink (frames 2-3), one missing frame (6)."""
    return pd.DataFrame(
        {
            "timestamp_ms": np.arange(10) * 100,
            "face_detected": [True] * 6 + [False] + [True] * 3,
            "held": [False] * 7 + [True] + [False] * 2,
            "ear_norm": [1.0, 1.0, 0.5, 0.5, 1.0, 1.0, NAN, 1.0, 1.0, 1.0],
            "mar_delta": [0, 0, 0, 0, 0.6, 0.6, NAN, 0, 0, 0],
            "yaw": [10.0] * 5 + [20, NAN, 20, 20, 20],
            "pitch": [5.0] * 6 + [NAN] + [5.0] * 3,
            "roll": [0.0] * 6 + [NAN] + [0.0] * 3,
            "closure_norm_s": [0, 0, 0, 0.1, 0, 0, NAN, 0, 0, 0],
        }
    )


def test_window_stats_hand_checked():
    s = window_stats(hand_window(), **STAT_ARGS)

    assert list(s) == list(STAT_NAMES)
    # ear_norm over 9 measured frames: seven 1.0s and two 0.5s
    assert s["ear_norm_mean"] == pytest.approx(8 / 9)
    assert s["ear_norm_std"] == pytest.approx(math.sqrt(126 / 2916))
    assert (s["ear_norm_min"], s["ear_norm_max"]) == (0.5, 1.0)
    assert s["mar_delta_mean"] == pytest.approx(1.2 / 9)
    assert (s["mar_delta_min"], s["mar_delta_max"]) == (0.0, 0.6)
    assert s["perclos"] == pytest.approx(2 / 9)
    assert s["max_closure_s"] == pytest.approx(0.1)
    assert s["blink_rate"] == pytest.approx(60 / 0.9)  # 1 blink over 0.9 s
    # yaw: five 10s and four 20s -> mean 130/9, var 2000/81
    assert s["yaw_mean"] == pytest.approx(130 / 9)
    assert s["yaw_var"] == pytest.approx(2000 / 81)
    assert (s["pitch_mean"], s["pitch_var"]) == (5.0, 0.0)
    assert s["valid_fraction"] == pytest.approx(0.9)
    assert s["held_fraction"] == pytest.approx(0.1)


def test_window_without_measurements_is_nan_not_zero():
    w = hand_window()
    for column in ("ear_norm", "mar_delta", "yaw", "pitch", "roll", "closure_norm_s"):
        w[column] = NAN
    s = window_stats(w, **STAT_ARGS)

    assert s["valid_fraction"] == 0.0
    assert s["held_fraction"] == pytest.approx(0.1)
    for name in STAT_NAMES:
        if name not in ("valid_fraction", "held_fraction"):
            assert np.isnan(s[name]), name


def test_single_frame_window_has_no_blink_rate():
    s = window_stats(hand_window().iloc[:1], **STAT_ARGS)
    assert np.isnan(s["blink_rate"])
    assert s["perclos"] == 0.0


def test_empty_window_raises():
    with pytest.raises(ValueError, match="empty"):
        window_stats(hand_window().iloc[:0], **STAT_ARGS)
