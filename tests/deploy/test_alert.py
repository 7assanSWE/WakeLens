import math

import pytest

from drowsiness.config import load_config
from drowsiness.deploy.alert import AlertController, AlertLevel, AlertPolicy

N, W, A = AlertLevel.NONE, AlertLevel.WARNING, AlertLevel.ALARM
POLICY = AlertPolicy(
    score_threshold=0.5,
    windows_to_warn=2,
    windows_to_clear=2,
    escalate_after_s=10,
    eyes_closed_alarm_s=2.0,
    alarm_min_s=3.0,
)


def feed_windows(controller, scores, step_s=5.0):
    return [controller.on_window((i + 1) * step_s, s) for i, s in enumerate(scores)]


def test_single_drowsy_window_does_not_alert():
    assert feed_windows(AlertController(POLICY), [0.9, 0.1, 0.9, 0.2]) == [N] * 4


def test_warn_then_escalate_then_clear():
    # windows every 5 s: drowsy at 5, 10 (warn at 10), 15, 20 (10 s after warning
    # -> alarm), then two alert windows clear it.
    levels = feed_windows(AlertController(POLICY), [0.9, 0.9, 0.9, 0.9, 0.1, 0.1])
    assert levels == [N, W, W, A, A, N]


def test_warning_clears_without_escalating():
    levels = feed_windows(AlertController(POLICY), [0.8, 0.8, 0.2, 0.2, 0.2])
    assert levels == [N, W, W, N, N]


def test_one_alert_window_does_not_clear_an_alarm():
    levels = feed_windows(AlertController(POLICY), [0.9] * 4 + [0.1, 0.9, 0.1, 0.1])
    assert levels == [N, W, W, A, A, A, A, N]


def test_threshold_is_inclusive():
    assert feed_windows(AlertController(POLICY), [0.5, 0.5]) == [N, W]


def test_eyes_closed_triggers_immediate_alarm_and_latches():
    c = AlertController(POLICY)
    assert c.on_frame(0.0, 0.0) == N
    assert c.on_frame(1.0, 1.9) == N
    assert c.on_frame(1.1, 2.0) == A  # closed 2 s -> alarm now
    assert c.on_frame(2.0, 0.0) == A  # eyes open but alarm held for 3 s
    assert c.on_frame(4.2, 0.0) == N  # >= 3 s since trigger and eyes open
    assert c.on_frame(4.3, math.nan) == N


def test_eyes_alarm_waits_for_open_eyes_even_after_min_time():
    c = AlertController(POLICY)
    c.on_frame(0.0, 2.5)
    assert c.on_frame(5.0, 7.5) == A  # still closed
    assert c.on_frame(5.1, 0.0) == N


def test_level_is_the_higher_of_both_sources():
    c = AlertController(POLICY)
    feed_windows(c, [0.9, 0.9])  # WARNING from windows
    assert c.level == W
    assert c.on_frame(11.0, 2.2) == A
    assert c.on_frame(15.0, 0.0) == W  # eyes alarm clears, window warning remains


def test_events_are_logged():
    c = AlertController(POLICY)
    feed_windows(c, [0.9, 0.9, 0.1, 0.1])
    assert [(e.t_s, e.old, e.new) for e in c.events] == [(10.0, N, W), (20.0, W, N)]
    assert "2 drowsy windows" in c.events[0].reason


def test_invalid_input_and_policy_raise():
    with pytest.raises(ValueError, match="finite"):
        AlertController(POLICY).on_window(5.0, math.nan)
    with pytest.raises(ValueError):
        AlertPolicy(0.5, 0, 1, 10, 2, 3)


def test_policy_from_config():
    policy = AlertPolicy.from_config(load_config())
    assert policy.windows_to_warn >= 1
