import cv2
import numpy as np
import pandas as pd
import pytest

from drowsiness.evaluation.switch import (
    fit_switch_cut,
    frame_brightness,
    images_brightness,
    switch_scores,
    video_brightness,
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


def test_video_and_image_sampling_fail_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        video_brightness(tmp_path / "missing.mp4", 15)
    (tmp_path / "broken.mp4").write_bytes(b"not a video")
    with pytest.raises(ValueError):
        video_brightness(tmp_path / "broken.mp4", 15)
    with pytest.raises(ValueError, match="Could not read image"):
        images_brightness([tmp_path / "missing.jpg"], 15)


def test_video_sampling_takes_every_nth_frame(tmp_path):
    path = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (16, 16))
    for _ in range(31):
        writer.write(np.full((16, 16, 3), 120, np.uint8))
    writer.release()
    samples, frames = video_brightness(path, 15)
    assert frames == 31 and samples["frame"].tolist() == [0, 15, 30]
