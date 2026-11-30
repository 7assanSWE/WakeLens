import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from drowsiness.config import PROJECT_ROOT, load_config
from drowsiness.models.base import MODEL_FEATURES


def load_script(name):
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def windows(prefix, n_subjects, seed, **tags):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_subjects):
        for session, label in (("alert", 0), ("drowsy", 1)):
            for k in range(10):
                features = {f: rng.normal() for f in MODEL_FEATURES}
                features["ear_norm_mean"] = 1.0 - 0.3 * label + rng.normal(0, 0.1)
                rows.append(
                    {
                        "subject_id": f"{prefix}{i:02d}",
                        "session_id": session,
                        "window_index": k,
                        "start_ms": 5000 * k,
                        "end_ms": 5000 * k + 30000,
                        **{name: fn(i) for name, fn in tags.items()},
                        **features,
                        "label": label,
                        "usable": True,
                    }
                )
    table = pd.DataFrame(rows)
    table["label"] = table["label"].astype("Int64")
    return table


@pytest.fixture
def setup(tmp_path):
    processed = tmp_path / "processed"
    for name, table in {
        "dsa": windows(
            "a-",
            8,
            0,
            lighting=lambda i: "night" if i % 2 else "day",
            partition=lambda i: "eval" if i >= 6 else "train",
        ),
        "dsb": windows(
            "b-", 6, 1, lighting=lambda i: "day", vigilance=lambda i: "alert"
        ),
    }.items():
        (processed / name).mkdir(parents=True)
        table.to_parquet(processed / name / "windows.parquet", index=False)
    (processed / "dsa" / "windows.meta.json").write_text(
        json.dumps(
            {
                "sessions": {
                    "a/x": {
                        "calibration_start_s": 0.0,
                        "calibration": {"is_acceptable": True},
                    }
                }
            }
        )
    )
    (processed / "dsb" / "folds.json").write_text(
        json.dumps({"1": ["b-00", "b-01"], "2": ["b-02", "b-03"]})
    )

    config = load_config()
    config["paths"].update(
        processed_dir=str(processed),
        reports_dir=str(tmp_path / "reports"),
        models_dir=str(tmp_path / "models"),
    )
    config["datasets"]["dsa"] = {"holdout": {"partition": "eval"}}
    config["datasets"]["dsb"] = {}
    config["datasets"]["pooled"] = {"sources": ["dsa", "dsb"]}
    config["models"]["random_forest"] = {"n_estimators": [10], "max_depth": [3]}
    config["models"]["xgboost"] = {
        "n_estimators": [10],
        "max_depth": [2],
        "learning_rate": [0.3],
    }
    config["models"]["logistic_regression"] = {"C": [1.0]}
    config["cv"].update(
        bootstrap_n=30,
        inner_folds=2,
        outer_folds=3,
        rungs=["ear_threshold", "logistic_regression"],
    )
    config["evaluation"]["min_subjects_for_claim"] = 2
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return dict(tmp=tmp_path, config=str(path), reports=tmp_path / "reports")


def test_run_cv_writes_reports_models_and_holdout(setup):
    out = load_script("run_cv").main(["--dataset", "dsa", "--config", setup["config"]])

    for name in (
        "cv_predictions.parquet",
        "cv_summary.csv",
        "cv_folds.csv",
        "conditions_lighting.csv",
        "coverage.csv",
        "alerts_sessions.csv",
        "final_model.json",
        "holdout_report.csv",
        "holdout_conditions_lighting.csv",
    ):
        assert (out / name).is_file(), name
    predictions = pd.read_parquet(out / "cv_predictions.parquet")
    # Holdout subjects (a-06, a-07) never enter cross-validation.
    assert set(predictions["subject_id"]) == {f"a-{i:02d}" for i in range(6)}
    holdout = pd.read_parquet(out / "holdout_predictions.parquet")
    assert set(holdout["subject_id"]) == {"a-06", "a-07"}
    final = json.loads((out / "final_model.json").read_text())
    assert final["subjects"] == 6 and 0 < final["threshold"] < 1
    comparison = pd.read_csv(setup["reports"] / "dsa" / "baseline_comparison.csv")
    assert comparison["model"].tolist()[:3] == [
        "majority_class",
        "ear_threshold",
        "hand_rule",
    ]
    assert (setup["tmp"] / "models" / "dsa" / "xgboost.joblib").is_file()
    lighting = pd.read_csv(out / "conditions_lighting.csv").set_index("condition")
    assert lighting.loc["day", "target"] == 0.75
    assert lighting.loc["night", "target"] == 0.70

    report = load_script("spec_report").main(
        ["--dataset", "dsa", "--config", setup["config"]]
    )
    text = report.read_text()
    assert "holdout subjects" in text and "| Spec 7 |" in text


def test_predefined_folds_from_processed_folder(setup):
    out = load_script("run_cv").main(
        ["--dataset", "dsb", "--no-final", "--config", setup["config"]]
    )
    assert (out / "vigilance_scores.csv").is_file()
    folds = json.loads((out / "folds_used.json").read_text())
    assert set(folds) == {"1", "2"}
    assert {"b-00", "b-01"} <= set(folds["1"])


def test_pool_then_cross_validation_experiment(setup, tmp_path):
    load_script("pool_windows").main(["--name", "pooled", "--config", setup["config"]])
    pooled = pd.read_parquet(tmp_path / "processed" / "pooled" / "windows.parquet")
    assert set(pooled["source"]) == {"dsa", "dsb"}

    spec = tmp_path / "exp.yaml"
    spec.write_text(
        yaml.safe_dump(
            {
                "name": "D_test",
                "train": ["dsa", "dsb"],
                "test": ["dsa", "dsb"],
                "config_overrides": {"cv": {"weighting": "source_subject"}},
            }
        )
    )
    out = load_script("run_experiment").main([str(spec), "--config", setup["config"]])
    assert (out / "conditions_source.csv").is_file()
    assert (out / "holdout_report.csv").is_file()  # dsa's eval subjects
    summary = pd.read_csv(setup["reports"] / "experiments" / "summary.csv")
    assert summary["experiment"].tolist() == ["D_test"]
    assert summary.loc[0, "mode"] == "cross_validation"
    # Re-running replaces the row instead of duplicating it.
    load_script("run_experiment").main([str(spec), "--config", setup["config"]])
    summary = pd.read_csv(setup["reports"] / "experiments" / "summary.csv")
    assert len(summary) == 1


def test_transfer_experiment(setup, tmp_path):
    spec = tmp_path / "t.yaml"
    spec.write_text(yaml.safe_dump({"name": "T", "train": ["dsb"], "test": ["dsa"]}))
    out = load_script("run_experiment").main([str(spec), "--config", setup["config"]])
    predictions = pd.read_parquet(out / "transfer_predictions.parquet")
    # Tested on dsa's non-holdout subjects only, by every rung.
    assert set(predictions["subject_id"]) == {f"a-{i:02d}" for i in range(6)}
    assert set(predictions["rung"]) == {"ear_threshold", "logistic_regression"}
    meta = json.loads((out / "transfer_meta.json").read_text())
    assert meta["chosen_rung"] in {"ear_threshold", "logistic_regression"}
    assert (out / "transfer_conditions_lighting.csv").is_file()
    report = load_script("spec_report").main(
        ["--experiment", "T", "--config", setup["config"]]
    )
    assert "transfer test" in report.read_text()

    bad = tmp_path / "bad.yaml"
    bad.write_text(
        yaml.safe_dump({"name": "B", "train": ["dsa", "dsb"], "test": ["dsa"]})
    )
    with pytest.raises(ValueError, match="disjoint"):
        load_script("run_experiment").main([str(bad), "--config", setup["config"]])
