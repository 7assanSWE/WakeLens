import math

import numpy as np
import pytest

from drowsiness.evaluation.metrics import (
    METRIC_NAMES,
    confusion_counts,
    full_report,
    ranking_metrics,
)

# 10 windows: 4 drowsy, 6 alert
Y_TRUE = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
Y_SCORE = np.array([0.9, 0.8, 0.6, 0.3, 0.7, 0.4, 0.2, 0.2, 0.1, 0.1])
# At threshold 0.5 -> predictions 1,1,1,0 | 1,0,0,0,0,0
# tp=3, fn=1, fp=1, tn=5


def test_confusion_counts_hand_checked():
    y_pred = (Y_SCORE >= 0.5).astype(int)
    assert confusion_counts(Y_TRUE, y_pred) == {"tp": 3, "fp": 1, "tn": 5, "fn": 1}


def test_full_report_hand_checked():
    r = full_report(Y_TRUE, Y_SCORE, threshold=0.5)

    assert r["accuracy"] == pytest.approx(8 / 10)
    assert r["precision"] == pytest.approx(3 / 4)
    assert r["recall"] == pytest.approx(3 / 4)
    assert r["specificity"] == pytest.approx(5 / 6)
    assert r["f1"] == pytest.approx(2 * 3 / (2 * 3 + 1 + 1))
    assert r["fpr"] == pytest.approx(1 / 6)
    assert r["fnr"] == pytest.approx(1 / 4)
    # ROC-AUC = fraction of (drowsy, alert) pairs ranked correctly.
    # Drowsy 0.9, 0.8 beat all 6 alerts; 0.6 beats 5 (not 0.7); 0.3 beats 4.
    assert r["roc_auc"] == pytest.approx((6 + 6 + 5 + 4) / 24)
    # Average precision: precision at each drowsy hit, ranked by score:
    # ranks 1, 2 (P=1, 1), rank 4 (P=3/4), rank 6 (P=4/6) -> mean of the four.
    assert r["pr_auc"] == pytest.approx((1 + 1 + 3 / 4 + 4 / 6) / 4)
    assert (r["n"], r["positives"], r["threshold"]) == (10, 4, 0.5)
    assert set(METRIC_NAMES) <= set(r)


def test_threshold_moves_the_operating_point():
    r = full_report(Y_TRUE, Y_SCORE, threshold=0.25)
    # predictions: 1,1,1,1 | 1,1,0,0,0,0 -> tp 4, fp 2
    assert (r["tp"], r["fp"], r["tn"], r["fn"]) == (4, 2, 4, 0)
    assert r["recall"] == 1.0
    assert r["fnr"] == 0.0


def test_undefined_ratios_are_nan_not_zero():
    # Nothing predicted drowsy -> precision undefined;
    # no drowsy windows -> recall undefined.
    r = full_report(np.zeros(4, int), np.full(4, 0.1))
    assert math.isnan(r["precision"])
    assert math.isnan(r["recall"])
    assert math.isnan(r["fnr"])
    assert math.isnan(r["roc_auc"])  # single class
    assert math.isnan(r["pr_auc"])
    assert r["specificity"] == 1.0
    assert r["accuracy"] == 1.0


def test_constant_scores_have_chance_roc_auc():
    assert ranking_metrics(Y_TRUE, np.full(10, 0.5))["roc_auc"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "y_true, y_score, match",
    [
        (np.array([]), np.array([]), "non-empty"),
        (np.array([0, 2]), np.array([0.1, 0.2]), "only 0 and 1"),
        (np.array([0, 1]), np.array([0.1]), "Shape mismatch"),
        (np.array([0, 1]), np.array([0.1, np.nan]), "non-finite"),
    ],
)
def test_invalid_input_raises(y_true, y_score, match):
    with pytest.raises(ValueError, match=match):
        full_report(y_true, y_score)


def test_balanced_accuracy_and_macro_f1_hand_checked():
    r = full_report(Y_TRUE, Y_SCORE, threshold=0.5)
    assert r["balanced_accuracy"] == pytest.approx((3 / 4 + 5 / 6) / 2)
    f1_alert = 2 * 5 / (2 * 5 + 1 + 1)
    assert r["macro_f1"] == pytest.approx((6 / 8 + f1_alert) / 2)


def test_balanced_accuracy_undefined_with_one_class():
    r = full_report(np.zeros(4, dtype=int), np.array([0.1, 0.2, 0.7, 0.9]))
    assert math.isnan(r["balanced_accuracy"])


def test_report_from_predictions_uses_given_decisions():
    from drowsiness.evaluation.metrics import report_from_predictions

    # Every row predicted alert, whatever its score.
    r = report_from_predictions(Y_TRUE, Y_SCORE, np.zeros(10, dtype=int))
    assert (r["tp"], r["tn"]) == (0, 6)
    assert r["roc_auc"] == pytest.approx(full_report(Y_TRUE, Y_SCORE)["roc_auc"])
    assert "threshold" not in r
