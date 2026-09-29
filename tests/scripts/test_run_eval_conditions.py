import importlib.util
import json

import pandas as pd
import pytest
import yaml

from drowsiness.config import PROJECT_ROOT, load_config
from drowsiness.datasets.split import LeakageError


def load_script(name: str):
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Synthetic dataset taken through run_windows and run_train."""
    tmp = tmp_path_factory.mktemp("eval")
    config = load_config()
    for key in ("processed_dir", "raw_dir", "splits_dir", "reports_dir", "models_dir"):
        config["paths"][key] = str(tmp / key)
    config["windowing"].update(window_s=10, step_s=5)
    config["models"]["logistic_regression"] = {"C": [1.0]}
    config["models"]["random_forest"] = {"n_estimators": [20], "max_depth": [4]}
    config["models"]["xgboost"] = {
        "n_estimators": [20],
        "max_depth": [2],
        "learning_rate": [0.1],
    }
    config["datasets"]["synthetic"] = {
        "labels_path": str(tmp / "raw_dir/synthetic/labels.csv"),
        "sessions_path": str(tmp / "raw_dir/synthetic/sessions.csv"),
    }
    config_path = tmp / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    common = ["--config", str(config_path)]
    load_script("make_synthetic_dataset").main(
        ["--subjects", "12", "--duration-s", "120", *common]
    )
    load_script("run_windows").main(["--dataset", "synthetic", *common])
    load_script("run_train").main(["--dataset", "synthetic", *common])
    return dict(tmp=tmp, args=["--dataset", "synthetic", *common])


def test_writes_day_and_night_rows_with_full_metrics(trained):
    out = load_script("run_eval_conditions").main(trained["args"])

    assert out.name == "day_night_report.csv"
    # With the default seed (42) the two test subjects are one day and one
    # night subject; a different seed could put both under one lighting.
    report = pd.read_csv(out).set_index("condition")
    assert list(report.index) == ["day", "night"]
    for column in ("accuracy", "precision", "recall", "specificity", "f1"):
        assert column in report.columns
    for column in ("fpr", "fnr", "roc_auc", "pr_auc", "subjects", "drowsy_rate"):
        assert column in report.columns
    assert (report["split"] == "test").all()
    assert report.loc["day", "target"] == 0.75
    assert report.loc["night", "target"] == 0.70
    assert report["meets_target"].notna().all()


def test_confound_summary_is_written(trained):
    out = load_script("run_eval_conditions").main(trained["args"])
    confounds = json.loads(
        out.with_name("day_night_confounds.json").read_text(encoding="utf-8")
    )
    per = confounds["per_condition"]
    assert set(per) == {"day", "night"}
    assert per["day"]["subjects"] + per["night"]["subjects"] == 2  # 2 test subjects
    # Synthetic subjects are recorded under one lighting only: must be flagged.
    assert confounds["shared_subjects"] == []
    assert any("different people" in w for w in confounds["warnings"])


def test_default_model_is_best_on_validation(trained):
    out = load_script("run_eval_conditions").main(trained["args"])
    comparison = pd.read_csv(
        trained["tmp"] / "reports_dir/synthetic/baseline_comparison.csv"
    )
    chosen = pd.read_csv(out)["model"].iloc[0]
    assert (
        comparison.set_index("model").loc[chosen, "roc_auc"]
        == comparison["roc_auc"].max()
    )


def test_explicit_model_and_validation_split(trained):
    out = load_script("run_eval_conditions").main(
        [*trained["args"], "--model", "hand_rule", "--split", "val"]
    )
    report = pd.read_csv(out)
    assert (report["model"] == "hand_rule").all()
    assert (report["split"] == "val").all()


def test_choose_model_breaks_ties_toward_simpler_rung():
    script = load_script("run_eval_conditions")
    comparison = pd.DataFrame(
        {"rung": [0, 3, 4], "model": ["a", "b", "c"], "roc_auc": [0.5, 0.9, 0.9]}
    )
    assert script.choose_model(comparison, "roc_auc") == "b"


def test_corrupted_split_aborts(trained, tmp_path):
    split_file = trained["tmp"] / "splits_dir/synthetic_split.json"
    original = split_file.read_text(encoding="utf-8")
    payload = json.loads(original)
    payload["splits"]["test"].append(payload["splits"]["train"][0])
    split_file.write_text(json.dumps(payload), encoding="utf-8")
    try:
        with pytest.raises(LeakageError):
            load_script("run_eval_conditions").main(trained["args"])
    finally:
        split_file.write_text(original, encoding="utf-8")
