import json

import numpy as np
import pandas as pd
import pytest

from drowsiness.calibration.baseline import CalibrationResult
from drowsiness.models.sequences import (
    SEQUENCE_CHANNELS,
    calibration_from_dict,
    downsample,
    frame_channels,
    load_session_channels,
    pool_factor,
    window_sequences,
)

NAN = np.nan


def normalized_frames():
    return pd.DataFrame(
        {
            "ear_norm": [1.0, NAN, 0.5],
            "mar_delta": [0.0, NAN, 0.6],
            "yaw": [1.0, NAN, 2.0],
            "pitch": [5.0, NAN, 20.0],
            "roll": [0.0, NAN, -3.0],
        }
    )


def test_frame_channels_zero_fill_with_measured_flag():
    channels = frame_channels(normalized_frames())
    assert channels.dtype == np.float32
    assert channels.shape == (3, len(SEQUENCE_CHANNELS))
    np.testing.assert_array_equal(channels[1], [0, 0, 0, 0, 0, 0])  # missing face
    np.testing.assert_allclose(channels[2], [0.5, 0.6, 2.0, 20.0, -3.0, 1.0])


def test_pool_factor_and_downsample_hand_checked():
    assert (
        pool_factor(30, 10) == 3
        and pool_factor(10, 10) == 1
        and pool_factor(5, 10) == 1
    )
    x = np.arange(14, dtype=np.float32).reshape(7, 2)  # rows [0,1],[2,3],...
    np.testing.assert_allclose(downsample(x, 3), [[2, 3], [8, 9]])  # 7th row dropped
    with pytest.raises(ValueError, match="pooled"):
        downsample(x[:2], 3)


def test_calibration_round_trip():
    result = CalibrationResult(0.3, 0.02, 0.01, 0.033, 290, 300, ())
    assert calibration_from_dict(result.to_dict()) == result


def test_sequences_from_windows_table(tmp_path):
    # One session at 30 fps, 60 frames; EAR 0.3 with baseline 0.3 -> ear_norm 1
    folder = tmp_path / "s01"
    folder.mkdir()
    n = 60
    stream = pd.DataFrame(
        {
            "frame_index": np.arange(n),
            "timestamp_ms": np.round(np.arange(n) * 1000 / 30).astype(int),
            "face_detected": True,
            "ear_left": 0.3,
            "ear_right": 0.3,
            "ear": np.r_[np.full(30, 0.3), np.full(30, 0.15)],
            "mar": 0.02,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "held": False,
        }
    )
    stream.to_parquet(folder / "a.features.parquet", index=False)
    (folder / "a.meta.json").write_text(json.dumps({"fps": 30.0}), encoding="utf-8")
    calibration = CalibrationResult(0.3, 0.02, 0.0, 0.0, 30, 30, ()).to_dict()
    (tmp_path / "windows.meta.json").write_text(
        json.dumps({"sessions": {"s01/a": {"calibration": calibration}}}),
        encoding="utf-8",
    )
    windows = pd.DataFrame(
        {
            "subject_id": ["s01", "s01"],
            "session_id": ["a", "a"],
            "start_frame": [0, 30],
            "stop_frame": [30, 60],
        }
    )

    channels = load_session_channels(tmp_path, windows)
    sequences = window_sequences(windows, channels, sample_hz=10)

    assert sequences.shape == (2, 10, len(SEQUENCE_CHANNELS))  # 30 frames / 3
    np.testing.assert_allclose(sequences[0, :, 0], 1.0)  # alert window
    np.testing.assert_allclose(sequences[1, :, 0], 0.5)  # droopy window
    np.testing.assert_allclose(sequences[:, :, -1], 1.0)  # all measured


def test_missing_meta_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="run_windows"):
        load_session_channels(
            tmp_path, pd.DataFrame(columns=["subject_id", "session_id"])
        )
