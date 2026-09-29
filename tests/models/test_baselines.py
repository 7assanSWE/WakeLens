import numpy as np
import pandas as pd
import pytest

from drowsiness.config import load_config
from drowsiness.models.base import MODEL_FEATURES, check_xy
from drowsiness.models.baselines import (
    EarThresholdBaseline,
    HandTunedRule,
    MajorityClassBaseline,
)


def features(**columns) -> pd.DataFrame:
    """Feature table: given columns set, every other model feature 0."""
    n = len(next(iter(columns.values())))
    table = pd.DataFrame({name: np.zeros(n) for name in MODEL_FEATURES})
    for name, values in columns.items():
        table[name] = values
    return table


# --- shared validation -----------------------------------------------------


def test_check_xy_rejects_bad_input():
    X = features(perclos=[0.1, 0.2])
    with pytest.raises(ValueError, match="empty"):
        check_xy(X.iloc[:0])
    with pytest.raises(ValueError, match="missing columns"):
        check_xy(X.drop(columns=["perclos"]))
    with pytest.raises(ValueError, match="shape"):
        check_xy(X, np.array([1]))
    with pytest.raises(ValueError, match="0/1"):
        check_xy(X, np.array([0, 2]))


def test_quality_fractions_are_not_model_features():
    assert "valid_fraction" not in MODEL_FEATURES
    assert "held_fraction" not in MODEL_FEATURES
    assert "perclos" in MODEL_FEATURES


# --- majority class --------------------------------------------------------


def test_majority_scores_training_drowsy_rate():
    X = features(perclos=np.zeros(4))
    model = MajorityClassBaseline().fit(X, np.array([1, 0, 0, 0]))
    np.testing.assert_allclose(model.predict_scores(features(perclos=[0.9, 0.0])), 0.25)
    assert model.params() == {"drowsy_rate": 0.25}


def test_unfitted_model_raises():
    with pytest.raises(RuntimeError, match="fit"):
        MajorityClassBaseline().predict_scores(features(perclos=[0.1]))


# --- EAR threshold ---------------------------------------------------------


def test_ear_threshold_picks_the_separating_midpoint():
    X = features(ear_norm_mean=[0.5, 0.6, 0.9, 1.0])
    model = EarThresholdBaseline().fit(X, np.array([1, 1, 0, 0]))

    assert model.threshold == pytest.approx(0.75)  # midway between 0.6 and 0.9
    scores = model.predict_scores(features(ear_norm_mean=[0.75, 0.5, 1.0]))
    assert scores[0] == pytest.approx(0.5)
    assert scores[1] > 0.5 > scores[2]
    # scale 0.05: 0.25 below the threshold -> sigmoid(5)
    assert scores[1] == pytest.approx(1 / (1 + np.exp(-5)))


def test_ear_threshold_best_youden_with_overlap():
    # drowsy: 0.5, 0.7, 0.95; alert: 0.8, 0.9, 1.0
    X = features(ear_norm_mean=[0.5, 0.7, 0.95, 0.8, 0.9, 1.0])
    y = np.array([1, 1, 1, 0, 0, 0])
    # t=0.75: recall 2/3, spec 1 -> J=0.667 (best); t=0.975: recall 1, spec 1/3 -> 0.333
    assert EarThresholdBaseline().fit(X, y).threshold == pytest.approx(0.75)


def test_ear_threshold_predict_single_window():
    model = EarThresholdBaseline().fit(
        features(ear_norm_mean=[0.5, 1.0]), np.array([1, 0])
    )
    window = {name: 0.0 for name in MODEL_FEATURES} | {"ear_norm_mean": 0.75}
    assert model.predict(window) == pytest.approx(0.5)


def test_ear_threshold_rejects_nan_and_single_class():
    with pytest.raises(ValueError, match="NaN"):
        EarThresholdBaseline().fit(
            features(ear_norm_mean=[0.5, np.nan]), np.array([1, 0])
        )
    with pytest.raises(ValueError, match="both classes"):
        EarThresholdBaseline().fit(features(ear_norm_mean=[0.5, 0.6]), np.array([1, 1]))


# --- hand rule -------------------------------------------------------------

THRESHOLDS = dict(
    ear_norm_mean_below=0.8,
    perclos_at_least=0.15,
    max_closure_s_at_least=1.0,
    mar_delta_max_at_least=0.3,
    pitch_var_at_least=50.0,
)
WEIGHTS = dict(ear=1, perclos=2, closure=2, yawn=1, nod=1)  # total 7


def test_hand_rule_scores_hand_checked():
    X = features(
        ear_norm_mean=[1.0, 0.7, 1.0, 0.6],
        perclos=[0.0, 0.0, 0.2, 0.5],
        max_closure_s=[0.0, 0.0, 1.5, 3.0],
        mar_delta_max=[0.0, 0.0, 0.0, 0.4],
        pitch_var=[0.0, 0.0, 0.0, 80.0],
    )
    rule = HandTunedRule(THRESHOLDS, WEIGHTS)

    np.testing.assert_allclose(rule.predict_scores(X), [0, 1 / 7, 4 / 7, 1.0])
    assert rule.indicators(X).iloc[2].to_dict() == {
        "ear": False,
        "perclos": True,
        "closure": True,
        "yawn": False,
        "nod": False,
    }


def test_hand_rule_thresholds_are_inclusive_for_at_least():
    X = features(ear_norm_mean=[0.8], perclos=[0.15])
    fired = HandTunedRule(THRESHOLDS, WEIGHTS).indicators(X).iloc[0]
    assert not fired["ear"]  # strictly below
    assert fired["perclos"]  # at least


def test_hand_rule_from_config_and_fit_is_noop():
    rule = HandTunedRule.from_config(load_config())
    X = features(perclos=[0.0, 0.5])
    before = rule.predict_scores(X)
    rule.fit(X, np.array([1, 0]))
    np.testing.assert_array_equal(rule.predict_scores(X), before)


def test_hand_rule_rejects_bad_settings():
    with pytest.raises(ValueError, match="missing"):
        HandTunedRule({"perclos_at_least": 0.1}, WEIGHTS)
    with pytest.raises(ValueError, match="positive sum"):
        HandTunedRule(THRESHOLDS, {k: 0 for k in WEIGHTS})
