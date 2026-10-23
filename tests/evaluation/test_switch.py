import numpy as np
import pandas as pd
import pytest

from drowsiness.evaluation.switch import (
    fit_switch_cut,
    frame_brightness,
    switch_scores,
    window_brightness,
)


def test_frame_brightness_is_mean_gray():
    assert frame_brightness(np.full((4, 4, 3), 100, dtype=np.uint8)) == 100.0


def test_window_brightness_averages_samples_inside_each_window():
    samples = pd.DataFrame(
        {
            "subject_id": ["a"] * 4,
            "session_id": ["s"] * 4,
            "frame": [0, 15, 30, 45],
            "gray": [10.0, 20.0, 30.0, 40.0],
        }
    )
    windows = pd.DataFrame(
        {
            "subject_id": ["a", "a"],
            "session_id": ["s", "s"],
            "start_frame": [0, 30],
            "stop_frame": [30, 60],
        }
    )
    assert window_brightness(samples, windows).tolist() == [15.0, 35.0]
    with pytest.raises(ValueError, match="No brightness sample"):
        window_brightness(samples, windows.assign(start_frame=[100, 100]))


def test_cut_sits_in_the_gap_and_rejects_overlap():
    brightness = pd.Series([20.0, 40.0, 120.0, 130.0])
    night = pd.Series([True, True, False, False])
    assert fit_switch_cut(brightness, night) == 80.0
    with pytest.raises(ValueError, match="overlap"):
        fit_switch_cut(pd.Series([20.0, 125.0, 120.0]), pd.Series([True, True, False]))


def test_switch_uses_night_model_below_cut():
    scores = switch_scores(
        np.array([0.9, 0.9]), np.array([0.1, 0.1]), np.array([30.0, 120.0]), 80.0
    )
    assert scores.tolist() == [0.1, 0.9]
