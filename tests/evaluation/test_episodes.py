import math

import pandas as pd
import pytest

from drowsiness.config import load_config
from drowsiness.evaluation.episodes import (
    WindowAlertPolicy,
    coverage,
    replay_predictions,
    replay_session,
    summarize_alerts,
)

POLICY = WindowAlertPolicy(score_threshold=0.5, windows_to_warn=2, windows_to_clear=2)


def session(scores, labels, subject="a", name="s", threshold=0.5):
    return pd.DataFrame(
        {
            "subject_id": subject,
            "session_id": name,
            "end_ms": [30000 + 5000 * i for i in range(len(scores))],
            "score": scores,
            "label": pd.array(labels, dtype="Int64"),
            "threshold": threshold,
        }
    )


def test_false_alert_episode_while_alert():
    # Two drowsy-scored windows while labeled alert -> one false episode.
    r = replay_session(session([0.9, 0.9, 0.1, 0.1, 0.1], [0] * 5), POLICY, 5.0)
    assert r["alert_episodes"] == 1
    assert r["false_alert_episodes"] == 1
    assert r["alert_hours"] == pytest.approx(5 * 5 / 3600)
    assert r["detected"] is None and r["delay_s"] is None


def test_detection_delay_from_first_drowsy_window():
    # Drowsy from the 3rd window (t=40 s); warning needs 2 drowsy windows -> 45 s.
    r = replay_session(session([0.1, 0.1, 0.9, 0.9, 0.9], [0, 0, 1, 1, 1]), POLICY, 5.0)
    assert r["detected"] is True
    assert r["delay_s"] == pytest.approx(5.0)
    assert r["false_alert_episodes"] == 0


def test_missed_drowsy_session():
    r = replay_session(session([0.1, 0.9, 0.1, 0.9], [1, 1, 1, 1]), POLICY, 5.0)
    assert r["detected"] is False and r["delay_s"] is None


def test_per_session_threshold_and_summary():
    preds = pd.concat(
        [
            session([0.6, 0.6, 0.6], [1, 1, 1], name="x", threshold=0.7),
            session([0.6, 0.6, 0.6], [1, 1, 1], name="y", threshold=0.5),
            session([0.1] * 4, [0] * 4, name="z"),
        ]
    )
    rows = replay_predictions(preds, POLICY, 5.0).set_index("session_id")
    assert not rows.loc["x", "detected"]  # 0.6 never reaches its 0.7 threshold
    assert rows.loc["y", "detected"]
    totals = summarize_alerts(rows.reset_index())
    assert totals["drowsy_sessions"] == 2
    assert totals["missed_drowsy_sessions"] == 1
    assert totals["false_alerts_per_hour"] == 0
    assert totals["median_delay_s"] == pytest.approx(5.0)


def test_summary_without_alert_time_is_nan():
    totals = summarize_alerts(
        replay_predictions(session([0.9, 0.9], [1, 1]), POLICY, 5.0)
    )
    assert math.isnan(totals["false_alerts_per_hour"])


def test_coverage_by_label_and_condition():
    windows = pd.DataFrame(
        {
            "label": pd.array([1, 1, 0, None], dtype="Int64"),
            "usable": [True, False, True, True],
            "lighting": ["night", "night", "day", "day"],
        }
    )
    overall = coverage(windows).set_index("label")["coverage"]
    assert overall["drowsy"] == 0.5
    assert overall["all"] == 0.75
    by = coverage(windows, by="lighting").set_index(["lighting", "label"])
    assert by.loc[("night", "drowsy"), "coverage"] == 0.5
    assert by.loc[("day", "all"), "windows"] == 2


def test_window_alert_policy_from_config_and_validation():
    assert WindowAlertPolicy.from_config(load_config()) == WindowAlertPolicy()
    with pytest.raises(ValueError, match="windows_to_warn"):
        WindowAlertPolicy(windows_to_warn=0)
    with pytest.raises(ValueError, match="finite"):
        replay_session(session([math.nan], [0]), POLICY, 5.0)
