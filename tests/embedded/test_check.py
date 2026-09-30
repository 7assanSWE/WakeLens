import numpy as np
import pandas as pd
import pytest

from drowsiness.embedded.check import quantization_check
from drowsiness.models.base import MODEL_FEATURES, WindowClassifier

Y = np.array([1, 1, 1, 0, 0, 0])


class Fixed(WindowClassifier):
    """Returns preset scores regardless of input."""

    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=float)

    def fit(self, X, y):
        return self

    def predict_scores(self, X):
        return self.scores


X = pd.DataFrame(np.zeros((6, len(MODEL_FEATURES))), columns=MODEL_FEATURES)
ARGS = dict(threshold=0.5, metrics=["accuracy", "roc_auc"], max_drop=0.01)


def test_identical_models_pass():
    scores = [0.9, 0.8, 0.6, 0.4, 0.2, 0.1]
    row = quantization_check(Fixed(scores), Fixed(scores), X, Y, **ARGS)
    assert row["passes"] and row["failing_metrics"] == ""
    assert (row["accuracy_pre"], row["accuracy_post"], row["accuracy_delta"]) == (
        1,
        1,
        0,
    )
    assert row["max_abs_score_diff"] == 0 and row["decisions_changed"] == 0


def test_tiny_score_drift_that_flips_nothing_passes():
    pre = [0.9, 0.8, 0.6, 0.4, 0.2, 0.1]
    post = [s + 1e-6 for s in pre]
    row = quantization_check(Fixed(pre), Fixed(post), X, Y, **ARGS)
    assert row["passes"]
    assert row["max_abs_score_diff"] == pytest.approx(1e-6)


def test_flipped_decision_beyond_tolerance_fails():
    pre = [0.9, 0.8, 0.6, 0.4, 0.2, 0.1]
    post = [0.9, 0.8, 0.49, 0.4, 0.2, 0.1]  # one drowsy window now missed
    row = quantization_check(Fixed(pre), Fixed(post), X, Y, **ARGS)
    assert not row["passes"]
    assert row["decisions_changed"] == 1
    assert row["accuracy_delta"] == pytest.approx(-1 / 6)
    assert row["failing_metrics"] == "accuracy"  # ranking unchanged: AUC still 1


def test_improvement_never_fails():
    pre = [0.9, 0.8, 0.4, 0.6, 0.2, 0.1]
    post = [0.9, 0.8, 0.6, 0.4, 0.2, 0.1]
    assert quantization_check(Fixed(pre), Fixed(post), X, Y, **ARGS)["passes"]


def test_metric_undefined_before_and_after_is_ignored():
    y = np.ones(6, dtype=int)  # single class: ROC-AUC undefined
    scores = [0.9] * 6
    row = quantization_check(Fixed(scores), Fixed(scores), X, y, **ARGS)
    assert row["passes"]
