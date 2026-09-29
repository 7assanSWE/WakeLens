import math

import numpy as np
import pandas as pd
import pytest

from drowsiness.config import load_config, require
from drowsiness.windowing.windows import (
    STAT_NAMES,
    make_windows,
    window_count,
    window_stats,
    windows_to_table,
)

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


# --- make_windows ----------------------------------------------------------

FPS = 30.0


def session_stream(
    seconds: float, subject: str = "s01", session: str = "a", fps: float = FPS, **extra
) -> pd.DataFrame:
    """Calibrated stream of open eyes (ear_norm 1.0) with no gaps."""
    n = round(seconds * fps)
    stream = pd.DataFrame(
        {
            "subject_id": subject,
            "session_id": session,
            "frame_index": np.arange(n),
            "timestamp_ms": np.round(np.arange(n) * 1000 / fps).astype(int),
            "face_detected": True,
            "held": False,
            "ear_norm": 1.0,
            "mar_delta": 0.0,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
        }
    )
    return stream.assign(**extra)


WINDOW_ARGS = dict(fps=FPS, **STAT_ARGS)


@pytest.mark.parametrize(
    "window_s, step_s, expected",
    [
        (10, 5, 11),  # (1800 - 300) / 150 + 1
        (30, 5, 7),  # (1800 - 900) / 150 + 1
        (30, 30, 2),  # (1800 - 900) / 900 + 1
        (60, 5, 1),  # exactly one full window
        (61, 5, 0),  # stream shorter than a window
        (7, 4, 14),  # floor((1800 - 210) / 120) + 1 = 13 + 1
    ],
)
def test_60_second_stream_gives_hand_computed_window_count(window_s, step_s, expected):
    windows = make_windows(session_stream(60), window_s, step_s, **WINDOW_ARGS)

    assert len(windows) == expected
    for k, w in enumerate(windows):
        assert w.window_index == k
        assert len(w.frames) == round(window_s * FPS)
        assert w.start_frame == k * round(step_s * FPS)
        assert w.stop_frame - w.start_frame == round(window_s * FPS)


def test_window_length_and_step_come_from_config():
    cfg = load_config()
    window_s = require(cfg, "windowing.window_s")
    step_s = require(cfg, "windowing.step_s")
    windows = make_windows(session_stream(60), window_s, step_s, **WINDOW_ARGS)
    assert len(windows) == window_count(
        1800, round(window_s * FPS), round(step_s * FPS)
    )


def test_window_times():
    w = make_windows(session_stream(60), 10, 5, **WINDOW_ARGS)[1]
    assert (w.start_frame, w.stop_frame) == (150, 450)
    assert (w.start_ms, w.end_ms) == (5000, 15000)


def test_windows_never_cross_session_boundaries():
    first = session_stream(60, subject="s01", session="a")
    second = session_stream(40, subject="s01", session="b")
    stream = pd.concat([first, second], ignore_index=True)

    windows = make_windows(stream, 10, 5, **WINDOW_ARGS)

    assert len(windows) == 11 + 7  # (1800-300)/150+1 and (1200-300)/150+1
    for w in windows:
        assert set(w.frames["session_id"]) == {w.session_id}
        assert set(w.frames["subject_id"]) == {w.subject_id}
    assert [w.window_index for w in windows if w.session_id == "b"] == list(range(7))
    # The last window of session a ends exactly at its final frame.
    last_a = [w for w in windows if w.session_id == "a"][-1]
    assert last_a.stop_frame == 1800


def test_same_session_name_for_different_subjects_is_kept_apart():
    stream = pd.concat(
        [session_stream(20, subject="s01"), session_stream(20, subject="s02")],
        ignore_index=True,
    )
    windows = make_windows(stream, 10, 10, **WINDOW_ARGS)
    assert [(w.subject_id, w.window_index) for w in windows] == [
        ("s01", 0),
        ("s01", 1),
        ("s02", 0),
        ("s02", 1),
    ]


def test_start_offset_skips_calibration_period():
    windows = make_windows(session_stream(60), 10, 5, start_s=30, **WINDOW_ARGS)
    assert len(windows) == 5  # frames 900-1799: (900 - 300) / 150 + 1
    assert windows[0].start_frame == 900


def test_closure_started_before_window_counts_in_full():
    stream = session_stream(20)
    stream.loc[240:329, "ear_norm"] = 0.3  # closed from 8.0 s to 10.97 s
    w = make_windows(stream, 10, 10, **WINDOW_ARGS)[1]  # window 10-20 s
    # Closure began at frame 240 (8 s); last closed frame 329 is at ~10.967 s.
    assert w.stats["max_closure_s"] == pytest.approx((10967 - 8000) / 1000)


def test_condition_tags_are_attached():
    stream = session_stream(20, lighting="night", glasses="yes")
    w = make_windows(
        stream, 10, 10, condition_columns=["lighting", "glasses"], **WINDOW_ARGS
    )[0]
    assert w.conditions == {"lighting": "night", "glasses": "yes"}


def test_condition_varying_within_session_raises():
    stream = session_stream(20, lighting="day")
    stream.loc[300:, "lighting"] = "night"
    with pytest.raises(ValueError, match="constant"):
        make_windows(stream, 10, 10, condition_columns=["lighting"], **WINDOW_ARGS)


def test_missing_frames_raise():
    stream = session_stream(20).drop(index=[100])
    with pytest.raises(ValueError, match="contiguous"):
        make_windows(stream, 10, 10, **WINDOW_ARGS)


@pytest.mark.parametrize("window_s, step_s", [(0.03, 5), (10, 0.01)])
def test_too_short_window_or_step_raises(window_s, step_s):
    with pytest.raises(ValueError, match="frames"):
        make_windows(session_stream(20), window_s, step_s, **WINDOW_ARGS)


def test_window_labels_from_frame_labels():
    labels = np.full(600, np.nan)
    labels[:300] = 0  # window 0: alert
    labels[300:450] = 1  # window 1: half drowsy, half unlabeled -> 100% drowsy
    stream = session_stream(20, label=labels)
    stream.loc[0:59, "label"] = 1  # window 0: 60/300 = 20% drowsy

    w0, w1 = make_windows(stream, 10, 10, **WINDOW_ARGS)

    assert (w0.label, w0.label_fraction) == (0, pytest.approx(0.2))
    assert (w1.label, w1.label_fraction) == (1, 1.0)


def test_unlabeled_windows():
    no_column = make_windows(session_stream(10), 10, 10, **WINDOW_ARGS)[0]
    all_nan = make_windows(session_stream(10, label=np.nan), 10, 10, **WINDOW_ARGS)[0]
    for w in (no_column, all_nan):
        assert w.label is None
        assert np.isnan(w.label_fraction)


# --- windows_to_table ------------------------------------------------------


def test_windows_to_table_has_one_row_per_window():
    labels = np.r_[np.zeros(300), np.ones(300)]
    stream = pd.concat(
        [
            session_stream(20, session="a", lighting="day", label=labels),
            session_stream(10, session="b", lighting="night"),
        ],
        ignore_index=True,
    )
    windows = make_windows(
        stream, 10, 10, condition_columns=["lighting"], **WINDOW_ARGS
    )

    table = windows_to_table(windows)

    assert len(table) == 3
    assert table["session_id"].tolist() == ["a", "a", "b"]
    assert table["window_index"].tolist() == [0, 1, 0]
    assert table["lighting"].tolist() == ["day", "day", "night"]
    assert table["label"].tolist() == [0, 1, pd.NA]
    assert str(table["label"].dtype) == "Int64"
    assert table.loc[0, "perclos"] == windows[0].stats["perclos"]
    assert set(STAT_NAMES) <= set(table.columns)


def test_windows_to_table_empty():
    table = windows_to_table([])
    assert len(table) == 0
    assert {"subject_id", "perclos", "label"} <= set(table.columns)


def test_condition_name_clash_raises():
    stream = session_stream(10, perclos="x")
    windows = make_windows(stream, 10, 10, condition_columns=["perclos"], **WINDOW_ARGS)
    with pytest.raises(ValueError, match="clash"):
        windows_to_table(windows)
