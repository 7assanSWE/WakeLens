import numpy as np
import pandas as pd
import pytest

from drowsiness.config import load_config
from drowsiness.datasets.split import LeakageError
from drowsiness.evaluation.metrics import METRIC_NAMES
from drowsiness.models.base import MODEL_FEATURES
from drowsiness.models.ladder import (
    LADDER,
    choose_best_model,
    load_trained_model,
    train_ladder,
)


def small_config():
    config = load_config()
    config["models"]["logistic_regression"] = {"C": [0.1, 1.0]}
    config["models"]["random_forest"] = {"n_estimators": [20], "max_depth": [3, None]}
    config["models"]["xgboost"] = {
        "n_estimators": [20],
        "max_depth": [2],
        "learning_rate": [0.1],
    }
    return config


def windows_table(seed: int = 0) -> pd.DataFrame:
    """12 subjects: 8 train, 2 val, 2 test; drowsy windows look drowsy."""
    rng = np.random.default_rng(seed)
    rows = []
    splits = ["train"] * 8 + ["val"] * 2 + ["test"] * 2
    for i, split in enumerate(splits):
        for k in range(20):
            y = int(k >= 12)
            row = {name: rng.normal(0, 0.1) for name in MODEL_FEATURES}
            row.update(
                ear_norm_mean=1.0 - 0.3 * y + rng.normal(0, 0.05),
                perclos=0.05 + 0.3 * y + rng.normal(0, 0.03),
                max_closure_s=abs(rng.normal(0.3 + 1.5 * y, 0.2)),
                subject_id=f"s{i:02d}",
                split=split,
                usable=True,
                label=y,
            )
            rows.append(row)
    table = pd.DataFrame(rows)
    table["label"] = table["label"].astype("Int64")
    return table


def test_every_rung_gets_a_comparison_row():
    result = train_ladder(windows_table(), small_config())
    table = result.comparison

    assert table["model"].tolist() == list(LADDER)
    assert table["rung"].tolist() == list(range(len(LADDER)))
    assert set(METRIC_NAMES) <= set(table.columns)
    assert (table["n_train"] == 160).all() and (table["n_val"] == 40).all()
    assert (table["train_subjects"] == 8).all() and (table["val_subjects"] == 2).all()
    assert set(result.models) == set(LADDER)


def test_ladder_ordering_is_sensible_on_separable_data():
    table = train_ladder(windows_table(), small_config()).comparison.set_index("model")
    assert table.loc["majority_class", "roc_auc"] == pytest.approx(0.5)
    for name in ("ear_threshold", "logistic_regression", "random_forest", "xgboost"):
        assert table.loc[name, "roc_auc"] > 0.9, name


def test_trials_cover_every_grid_combination():
    trials = train_ladder(windows_table(), small_config()).trials
    assert trials.groupby("model").size().to_dict() == {
        "logistic_regression": 2,
        "random_forest": 2,
        "xgboost": 1,
    }
    assert trials.columns[0] == "model"


def test_test_split_is_never_used():
    table = windows_table()
    # Poison the test split: any use would raise (NaN features) or change results.
    poisoned = table.copy()
    poisoned.loc[poisoned["split"] == "test", list(MODEL_FEATURES)] = np.nan
    poisoned.loc[poisoned["split"] == "test", "label"] = (
        1 - poisoned.loc[poisoned["split"] == "test", "label"]
    )
    a = train_ladder(table, small_config()).comparison
    b = train_ladder(poisoned, small_config()).comparison
    pd.testing.assert_frame_equal(a, b)


def test_unusable_and_unlabeled_windows_are_skipped():
    table = windows_table()
    table.loc[table.index[:5], "usable"] = False
    table.loc[table.index[5:10], "label"] = pd.NA
    result = train_ladder(table, small_config())
    assert (result.comparison["n_train"] == 150).all()


def test_same_seed_same_results():
    a = train_ladder(windows_table(), small_config()).comparison
    b = train_ladder(windows_table(), small_config()).comparison
    pd.testing.assert_frame_equal(a, b)


def test_leaky_windows_raise():
    table = windows_table()
    table.loc[table.index[0], "split"] = "val"  # s00 now in train and val
    with pytest.raises(LeakageError, match="s00"):
        train_ladder(table, small_config())


def test_empty_validation_split_raises():
    table = windows_table()
    table.loc[table["split"] == "val", "usable"] = False
    with pytest.raises(ValueError, match="val split"):
        train_ladder(table, small_config())


def test_choose_best_model_breaks_ties_toward_simpler_rung():
    comparison = pd.DataFrame(
        {"rung": [0, 3, 4], "model": ["a", "b", "c"], "roc_auc": [0.5, 0.9, 0.9]}
    )
    assert choose_best_model(comparison, "roc_auc") == "b"
    with pytest.raises(ValueError, match="defined"):
        choose_best_model(comparison.assign(roc_auc=np.nan), "roc_auc")


def test_load_trained_model_picks_best_and_loads(tmp_path):
    import joblib

    from drowsiness.models.baselines import MajorityClassBaseline

    config = small_config()
    config["paths"].update(
        reports_dir=str(tmp_path / "r"), models_dir=str(tmp_path / "m")
    )
    (tmp_path / "r" / "ds").mkdir(parents=True)
    (tmp_path / "m" / "ds").mkdir(parents=True)
    pd.DataFrame(
        {"rung": [0, 1], "model": ["majority_class", "other"], "roc_auc": [0.9, 0.5]}
    ).to_csv(tmp_path / "r/ds/baseline_comparison.csv", index=False)
    joblib.dump(MajorityClassBaseline(), tmp_path / "m/ds/majority_class.joblib")

    name, model = load_trained_model(config, "ds")
    assert name == "majority_class"
    assert isinstance(model, MajorityClassBaseline)
    with pytest.raises(FileNotFoundError, match="other"):
        load_trained_model(config, "ds", "other")


def test_choose_best_model_skips_undeployable_rungs():
    comparison = pd.DataFrame(
        {
            "rung": [3, 6],
            "model": ["logistic_regression", "temporal_cnn"],
            "roc_auc": [0.90, 0.95],
            "deployable": [True, False],
        }
    )
    assert choose_best_model(comparison, "roc_auc") == "logistic_regression"
