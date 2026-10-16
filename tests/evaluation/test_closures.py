import math

import numpy as np
import pandas as pd
import pytest

from drowsiness.evaluation.closures import closure_episodes, threshold_table

OPEN, CLOSED = 1.0, 0.2


def test_episodes_are_runs_of_closed_frames():
    ear = np.array([OPEN, CLOSED, CLOSED, OPEN, CLOSED, CLOSED, CLOSED])
    episodes = closure_episodes(ear, fps=10, closed_threshold=0.7)
    assert episodes["start"].tolist() == [1, 4]
    assert episodes["frames"].tolist() == [2, 3]
    # The live closure timer reads 0 on the first closed frame.
    assert episodes["duration_s"].tolist() == pytest.approx([0.1, 0.2])


def test_missing_measurement_ends_a_run():
    ear = np.array([CLOSED, CLOSED, math.nan, CLOSED])
    episodes = closure_episodes(ear, fps=10, closed_threshold=0.7)
    assert episodes["frames"].tolist() == [2, 1]


def test_threshold_is_strict_and_open_eyes_give_no_episodes():
    assert closure_episodes(np.array([0.7, OPEN]), 30, 0.7).empty


def test_invalid_fps_raises():
    with pytest.raises(ValueError, match="fps"):
        closure_episodes(np.array([CLOSED]), 0, 0.7)


def test_threshold_table_counts_per_hour_of_each_label():
    episodes = pd.DataFrame(
        {
            "duration_s": [0.2, 0.9, 1.5, 0.9, 2.5, 3.0],
            "label": [0, 0, 0, 1, 1, np.nan],  # the unlabeled one is ignored
        }
    )
    table = threshold_table(episodes, {0: 2.0, 1: 0.5}, [0.8, 2.0])
    first, second = table.iloc[0], table.iloc[1]
    assert (first["alert_episodes"], first["drowsy_episodes"]) == (2, 2)
    assert first["false_alarms_per_hour"] == 1.0  # 2 episodes / 2 h
    assert first["drowsy_alerts_per_hour"] == 4.0  # 2 episodes / 0.5 h
    assert (second["alert_episodes"], second["drowsy_episodes"]) == (0, 1)


def test_threshold_table_without_footage_gives_nan():
    episodes = pd.DataFrame({"duration_s": [1.0], "label": [1]})
    table = threshold_table(episodes, {1: 1.0}, [0.8])
    assert math.isnan(table.loc[0, "false_alarms_per_hour"])
