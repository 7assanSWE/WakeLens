import numpy as np
import pandas as pd
import pytest

from drowsiness.config import load_config
from drowsiness.datasets.split import LeakageError
from drowsiness.models import cv
from drowsiness.models.cv import (
    check_folds,
    choose_rung,
    fit_final,
    make_subject_folds,
    run_cv,
    split_holdout,
    tune_threshold,
)

from .windows_factory import fast_config, make_windows


@pytest.fixture
def config():
    return fast_config(load_config())


def test_seeded_folds_cover_every_subject_once_and_balance_sources():
    windows = make_windows(10, source=lambda i: "a" if i < 6 else "b")
    folds = make_subject_folds(windows, 3, seed=1)
    check_folds(windows, folds)
    assert sorted(s for v in folds.values() for s in v) == sorted(
        windows["subject_id"].unique()
    )
    for subjects in folds.values():  # 6 'a' and 4 'b' subjects over 3 folds
        assert 1 <= sum(int(s[1:]) >= 6 for s in subjects) <= 2
    assert folds == make_subject_folds(windows, 3, seed=1)


def test_predefined_folds_are_kept_and_unlisted_subjects_dealt_in():
    windows = make_windows(5)
    folds = make_subject_folds(
        windows, 5, seed=0, predefined={"1": ["s00", "s01", "gone"], "2": ["s02"]}
    )
    assert set(folds) == {"1", "2"}
    assert {"s00", "s01"} <= set(folds["1"]) and "s02" in folds["2"]
    assert "gone" not in folds["1"]
    check_folds(windows, folds)


def test_check_folds_catches_leakage():
    windows = make_windows(3)
    with pytest.raises(LeakageError, match="in folds"):
        check_folds(windows, {"1": ["s00", "s01"], "2": ["s01", "s02"]})
    with pytest.raises(LeakageError, match="no fold"):
        check_folds(windows, {"1": ["s00"], "2": ["s01"]})


def test_split_holdout_moves_whole_subjects():
    windows = make_windows(4, partition=lambda i: "eval" if i == 3 else "train")
    kept, held = split_holdout(windows, {"partition": "eval"})
    assert set(held["subject_id"]) == {"s03"}
    assert "s03" not in set(kept["subject_id"])
    kept, held = split_holdout(windows, None)
    assert held.empty and len(kept) == len(windows)


def test_tune_threshold_objectives():
    y = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    t = tune_threshold(y, scores, "balanced_accuracy", 0.5)
    assert 0.6 < t <= 0.7  # separates perfectly
    assert tune_threshold(y, scores, "fixed", 0.42) == 0.42
    assert tune_threshold(np.zeros(3), scores[:3], "youden", 0.5) == 0.5
    with pytest.raises(ValueError, match="Unknown threshold"):
        tune_threshold(y, scores, "f2", 0.5)


def test_run_cv_scores_every_subject_once_out_of_fold(config):
    windows = make_windows(8, lighting=lambda i: "night" if i % 2 else "day")
    folds = make_subject_folds(windows, 4, seed=0)
    result = run_cv(
        windows, config, folds, ["ear_threshold", "logistic_regression"], ["lighting"]
    )
    preds = result.predictions
    for rung in ("ear_threshold", "logistic_regression"):
        part = preds[preds["rung"] == rung]
        assert len(part) == len(windows)
        assert part.groupby("subject_id")["fold"].nunique().max() == 1
        for fold, subjects in folds.items():
            assert set(part.loc[part["fold"] == fold, "subject_id"]) == set(subjects)
    assert set(preds["lighting"]) == {"day", "night"}
    lr = preds[preds["rung"] == "logistic_regression"]
    assert (lr["pred"] == lr["label"]).mean() > 0.9
    assert len(result.folds) == 2 * len(folds)


def test_outer_test_subjects_never_reach_selection(config, monkeypatch):
    windows = make_windows(6)
    folds = make_subject_folds(windows, 3, seed=0)
    seen = []
    real = cv.choose_rung

    def spy(rung, train, *args, **kwargs):
        seen.append(set(train["subject_id"]))
        return real(rung, train, *args, **kwargs)

    monkeypatch.setattr(cv, "choose_rung", spy)
    run_cv(windows, config, folds, ["logistic_regression"])
    for (fold, test_subjects), train_subjects in zip(folds.items(), seen, strict=True):
        assert not train_subjects & set(test_subjects), fold


def test_choose_rung_and_fit_final(config):
    windows = make_windows(6)
    choice = choose_rung(
        "logistic_regression",
        windows,
        config,
        inner_folds=3,
        weighting="subject",
        objective="balanced_accuracy",
    )
    assert choice.params["C"] in (0.1, 1.0)
    assert 0 < choice.threshold < 1
    model, final = fit_final(windows, config, "random_forest")
    assert final.params == {"max_depth": 3, "n_estimators": 20}
    assert model.predict_scores(windows).shape == (len(windows),)


def test_unlabeled_windows_are_scored_but_not_trained_on(config):
    windows = make_windows(6)
    windows.loc[windows["window_index"] == 0, "label"] = pd.NA
    result = run_cv(
        windows, config, make_subject_folds(windows, 3, seed=0), ["hand_rule"]
    )
    assert result.predictions["label"].isna().sum() == 12
