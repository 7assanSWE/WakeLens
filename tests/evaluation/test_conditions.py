import math

import numpy as np
import pandas as pd
import pytest

from drowsiness.evaluation.conditions import (
    check_targets,
    condition_confounds,
    evaluate_by_condition,
)
from drowsiness.models.base import MODEL_FEATURES, WindowClassifier


class PerclosModel(WindowClassifier):
    """Score = perclos (already in [0, 1]); fit does nothing."""

    def fit(self, X, y):
        return self

    def predict_scores(self, X):
        return X["perclos"].to_numpy()


def windows(rows) -> pd.DataFrame:
    """rows: (subject, lighting, label, perclos)."""
    table = pd.DataFrame(rows, columns=["subject_id", "lighting", "label", "perclos"])
    for name in MODEL_FEATURES:
        if name != "perclos":
            table[name] = 0.0
    table["usable"] = True
    table["label"] = table["label"].astype("Int64")
    return table


# day: 4 windows, all classified correctly at 0.5
# night: 4 windows, one drowsy window missed (perclos 0.3)
TABLE = windows(
    [
        ("a", "day", 1, 0.9),
        ("a", "day", 0, 0.1),
        ("b", "day", 1, 0.8),
        ("b", "day", 0, 0.2),
        ("c", "night", 1, 0.9),
        ("c", "night", 1, 0.3),
        ("d", "night", 0, 0.1),
        ("d", "night", 0, 0.2),
    ]
)


def test_evaluate_by_condition_hand_checked():
    results = evaluate_by_condition(PerclosModel(), TABLE, "lighting", threshold=0.5)

    assert list(results) == ["day", "night"]
    assert results["day"]["accuracy"] == 1.0
    assert (results["night"]["tp"], results["night"]["fn"]) == (1, 1)
    assert results["night"]["accuracy"] == pytest.approx(3 / 4)
    assert results["night"]["recall"] == pytest.approx(1 / 2)
    assert results["night"]["n"] == 4


def test_unusable_and_unlabeled_windows_are_excluded():
    table = TABLE.copy()
    table.loc[0, "usable"] = False
    table.loc[1, "label"] = pd.NA
    results = evaluate_by_condition(PerclosModel(), table, "lighting")
    assert results["day"]["n"] == 2


def test_single_class_condition_gives_nan_auc_not_error():
    table = TABLE[~((TABLE["lighting"] == "night") & (TABLE["label"] == 0))]
    results = evaluate_by_condition(PerclosModel(), table, "lighting")
    assert math.isnan(results["night"]["roc_auc"])


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda t: t.drop(columns=["lighting"]), "no condition column"),
        (lambda t: t.assign(lighting=[None] + ["day"] * 7), "no 'lighting' value"),
        (lambda t: t.assign(usable=False), "No usable labeled"),
    ],
)
def test_invalid_input_raises(mutate, match):
    with pytest.raises(ValueError, match=match):
        evaluate_by_condition(PerclosModel(), mutate(TABLE.copy()), "lighting")


# --- confounds -------------------------------------------------------------


def test_confounds_flag_disjoint_subjects():
    report = condition_confounds(TABLE, "lighting")

    assert report["per_condition"]["day"] == {
        "windows": 4,
        "subjects": 2,
        "subject_ids": ["a", "b"],
        "drowsy_rate": 0.5,
    }
    assert report["per_condition"]["night"]["subject_ids"] == ["c", "d"]
    assert report["shared_subjects"] == []
    assert report["drowsy_rate_gap"] == 0.0
    assert len(report["warnings"]) == 1
    assert "different people" in report["warnings"][0]


def test_confounds_with_shared_subjects_and_rate_gap():
    table = windows(
        [
            ("a", "day", 1, 0.9),
            ("a", "day", 0, 0.1),
            ("a", "night", 1, 0.9),
            ("a", "night", 1, 0.9),
            ("b", "night", 1, 0.9),
            ("b", "night", 0, 0.1),
        ]
    )
    report = condition_confounds(table, "lighting", max_rate_gap=0.1)

    assert report["shared_subjects"] == ["a"]
    assert report["drowsy_rate_gap"] == pytest.approx(0.75 - 0.5)
    assert len(report["warnings"]) == 1
    assert "drowsy rate differs by 0.25" in report["warnings"][0]


def test_confounds_single_condition_and_single_class():
    table = windows([("a", "day", 1, 0.9), ("b", "day", 1, 0.8)])
    warnings = condition_confounds(table, "lighting")["warnings"]
    assert any("only one lighting value" in w for w in warnings)
    assert any("single class" in w for w in warnings)


# --- targets ---------------------------------------------------------------


def test_check_targets():
    results = evaluate_by_condition(PerclosModel(), TABLE, "lighting")
    checks = check_targets(results, {"day": 0.75, "night": 0.80}, "accuracy")

    assert checks["day"] == {
        "metric": "accuracy",
        "value": 1.0,
        "target": 0.75,
        "meets_target": True,
    }
    assert checks["night"]["value"] == pytest.approx(0.75)
    assert checks["night"]["meets_target"] is False


def test_check_targets_nan_and_missing():
    results = {"day": {"roc_auc": np.nan}}
    assert (
        check_targets(results, {"day": 0.7}, "roc_auc")["day"]["meets_target"] is None
    )
    with pytest.raises(ValueError, match="night"):
        check_targets(results, {"night": 0.7}, "roc_auc")
