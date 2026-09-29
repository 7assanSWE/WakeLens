import numpy as np
import pytest

from drowsiness.features.temporal import (
    ClosedRun,
    blink_rate,
    closed_runs,
    closure_duration,
    perclos,
)

NAN = np.nan
THRESHOLD = 0.2

# 10 fps stream, 8 frames: open, open, closed x3, open, closed, open
EAR = np.array([0.3, 0.3, 0.1, 0.1, 0.1, 0.3, 0.1, 0.3])
T_MS = np.arange(8) * 100  # 0, 100, ..., 700


# --- closed runs -----------------------------------------------------------


def test_closed_runs_hand_checked():
    assert closed_runs(EAR, THRESHOLD) == [
        ClosedRun(start=2, stop=5, reopened=True),
        ClosedRun(start=6, stop=7, reopened=True),
    ]


def test_run_cut_off_by_missing_or_end_is_not_reopened():
    ear = np.array([0.1, 0.3, 0.1, NAN, 0.3, 0.1, 0.1])
    assert closed_runs(ear, THRESHOLD) == [
        ClosedRun(0, 1, reopened=True),
        ClosedRun(2, 3, reopened=False),  # followed by NaN
        ClosedRun(5, 7, reopened=False),  # runs to the end
    ]


def test_threshold_is_strict():
    assert closed_runs(np.array([0.2, 0.19999]), 0.2) == [ClosedRun(1, 2, False)]


# --- PERCLOS ---------------------------------------------------------------


def test_perclos_hand_checked():
    assert perclos(EAR, THRESHOLD) == pytest.approx(4 / 8)


def test_perclos_excludes_missing_frames():
    # 1 closed out of 3 measured frames
    assert perclos(np.array([0.3, NAN, 0.1, 0.3, NAN]), THRESHOLD) == pytest.approx(
        1 / 3
    )


def test_perclos_all_open_and_all_closed():
    assert perclos(np.full(5, 0.3), THRESHOLD) == 0.0
    assert perclos(np.full(5, 0.05), THRESHOLD) == 1.0


def test_perclos_raises_without_measurements():
    with pytest.raises(ValueError, match="no measured frames"):
        perclos(np.full(4, NAN), THRESHOLD)


def test_rejects_empty_or_2d_input():
    with pytest.raises(ValueError, match="1-D"):
        perclos(np.array([]), THRESHOLD)
    with pytest.raises(ValueError, match="1-D"):
        perclos(np.zeros((2, 2)), THRESHOLD)


# --- closure duration ------------------------------------------------------


def test_closure_duration_hand_checked():
    expected = [0, 0, 0.0, 0.1, 0.2, 0, 0.0, 0]
    np.testing.assert_allclose(closure_duration(EAR, T_MS, THRESHOLD), expected)


def test_closure_duration_is_nan_when_missing_and_restarts_after():
    ear = np.array([0.1, 0.1, NAN, 0.1, 0.1, 0.1])
    t = np.arange(6) * 100
    np.testing.assert_allclose(
        closure_duration(ear, t, THRESHOLD), [0.0, 0.1, NAN, 0.0, 0.1, 0.2]
    )


def test_closure_duration_uses_real_timestamps():
    # irregular frame spacing: closed at 0, 40, 130 ms
    ear = np.array([0.1, 0.1, 0.1, 0.3])
    t = np.array([0, 40, 130, 160])
    np.testing.assert_allclose(closure_duration(ear, t, THRESHOLD), [0, 0.04, 0.13, 0])


def test_closure_duration_validates_timestamps():
    with pytest.raises(ValueError, match="shape"):
        closure_duration(EAR, T_MS[:-1], THRESHOLD)
    with pytest.raises(ValueError, match="strictly increasing"):
        closure_duration(np.array([0.3, 0.3]), np.array([5, 5]), THRESHOLD)


# --- blink rate ------------------------------------------------------------


def test_blink_rate_hand_checked():
    # 2 blinks (0.2 s and 0.0 s long) over a 0.7 s span -> 2 / (0.7 / 60)
    assert blink_rate(EAR, T_MS, THRESHOLD, max_blink_s=0.5) == pytest.approx(
        2 * 60 / 0.7
    )


def test_long_closure_is_not_a_blink():
    # the 0.2 s run exceeds max_blink_s = 0.15, leaving 1 blink
    assert blink_rate(EAR, T_MS, THRESHOLD, max_blink_s=0.15) == pytest.approx(60 / 0.7)


def test_unfinished_runs_are_not_blinks():
    t = np.arange(4) * 100
    assert blink_rate(np.array([0.3, 0.3, 0.1, 0.1]), t, THRESHOLD, 0.5) == 0.0
    assert blink_rate(np.array([0.3, 0.1, NAN, 0.3]), t, THRESHOLD, 0.5) == 0.0


def test_blink_at_stream_start_counts():
    t = np.arange(3) * 100  # 0.2 s span, one blink -> 300 per minute
    assert blink_rate(np.array([0.1, 0.3, 0.3]), t, THRESHOLD, 0.5) == pytest.approx(
        300
    )


def test_blink_rate_raises_on_zero_span():
    with pytest.raises(ValueError, match="zero time"):
        blink_rate(np.array([0.3]), np.array([0]), THRESHOLD, 0.5)
