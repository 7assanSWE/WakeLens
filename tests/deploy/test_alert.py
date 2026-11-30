import math

import pytest

from drowsiness.config import load_config
from drowsiness.deploy.alert import AlertController, AlertLevel, AlertPolicy

POLICY = AlertPolicy(
    mild_closure_s=0.8,
    severe_closure_s=2.0,
    repeat_window_s=30.0,
    open_to_clear_s=0.3,
    min_alert_s=1.0,
)
N, W, A = AlertLevel.NONE, AlertLevel.WARNING, AlertLevel.ALARM


def close_eyes(c, start_s, duration_s, step_s=0.1):
    """Feed a closure from ``start_s`` lasting ``duration_s``; return the levels."""
    n = round(duration_s / step_s)
    return [c.on_frame(start_s + i * step_s, i * step_s) for i in range(n + 1)]


def open_eyes(c, start_s, duration_s, step_s=0.1):
    """Feed open-eye frames from ``start_s``; return the levels."""
    n = round(duration_s / step_s)
    return [c.on_frame(start_s + i * step_s, 0.0) for i in range(n + 1)]


def test_short_closures_do_nothing():
    c = AlertController(POLICY)
    assert set(close_eyes(c, 0.0, 0.7)) == {N}
    assert set(open_eyes(c, 1.0, 1.0)) == {N}


def test_mild_at_0_8_s_then_severe_at_2_s():
    c = AlertController(POLICY)
    levels = close_eyes(c, 0.0, 2.5)
    assert levels[7] == N and levels[8] == W  # 0.8 s closed -> mild
    assert levels[19] == W and levels[20] == A  # 2.0 s closed -> severe


def test_alert_stops_once_the_eyes_are_open():
    c = AlertController(POLICY)
    close_eyes(c, 0.0, 1.0)  # mild at 0.8 s
    assert c.on_frame(1.1, 0.0) == W  # just opened
    assert c.on_frame(1.5, 0.0) == W  # open 0.4 s, but on for only 0.7 s
    assert c.on_frame(1.8, 0.0) == N  # on for 1.0 s and eyes open -> stop


def test_a_blink_restarts_the_open_eyes_timer():
    c = AlertController(POLICY)
    close_eyes(c, 0.0, 2.0)  # severe at 2.0 s
    assert c.on_frame(3.0, 0.0) == A
    assert c.on_frame(3.2, 0.1) == A  # blink: not awake yet
    assert c.on_frame(3.3, 0.0) == A
    assert c.on_frame(3.6, 0.0) == N


def test_second_mild_within_30_s_is_severe():
    c = AlertController(POLICY)
    close_eyes(c, 0.0, 0.9)
    open_eyes(c, 1.0, 2.0)
    assert c.level == N
    levels = close_eyes(c, 20.0, 0.9)
    assert levels[8] == A  # second mild 20 s after the first -> severe
    assert "second mild" in c.events[-1].reason


def test_mild_after_30_s_stays_mild():
    c = AlertController(POLICY)
    close_eyes(c, 0.0, 0.9)
    open_eyes(c, 1.0, 2.0)
    assert close_eyes(c, 31.0, 0.9)[-1] == W


def test_repeats_chain_from_the_latest_mild():
    c = AlertController(POLICY)
    for start in (0.0, 25.0, 50.0):  # each 25 s after the previous one
        close_eyes(c, start, 0.9)
        open_eyes(c, start + 1.0, 2.0)
    assert [e.new for e in c.events if e.new != N] == [W, A, A]


def test_one_long_closure_counts_as_one_mild():
    c = AlertController(POLICY)
    close_eyes(c, 0.0, 1.5)
    assert c.level == W  # not escalated by its own later frames


def test_missing_face_neither_raises_nor_clears():
    c = AlertController(POLICY)
    assert c.on_frame(0.0, math.nan) == N
    close_eyes(c, 1.0, 1.0)
    assert c.on_frame(5.0, math.nan) == W
    assert c.on_frame(5.1, 0.0) == W
    assert c.on_frame(5.4, 0.0) == N


def test_events_are_logged():
    c = AlertController(POLICY)
    close_eyes(c, 0.0, 2.0)
    open_eyes(c, 2.1, 1.0)
    assert [(e.old, e.new) for e in c.events] == [(N, W), (W, A), (A, N)]
    assert c.events[0].t_s == pytest.approx(0.8)
    assert c.events[-1].reason == "eyes open again"


def test_invalid_policy_raises():
    with pytest.raises(ValueError, match="mild_closure_s"):
        AlertPolicy(mild_closure_s=2.0, severe_closure_s=2.0)
    with pytest.raises(ValueError, match="durations"):
        AlertPolicy(min_alert_s=-1.0)


def test_policy_from_config():
    policy = AlertPolicy.from_config(load_config())
    assert (policy.mild_closure_s, policy.severe_closure_s) == (0.8, 2.0)
    assert policy.repeat_window_s == 30.0
