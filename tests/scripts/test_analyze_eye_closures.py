import importlib.util

import pandas as pd
import pytest
import yaml

from drowsiness.config import PROJECT_ROOT, load_config


def load_script(name: str):
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def windowed(tmp_path_factory):
    """Synthetic dataset through run_windows, with a frozen split."""
    tmp = tmp_path_factory.mktemp("closures")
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
    load_script("run_train").main(["--dataset", "synthetic", *common])  # the split
    return dict(tmp=tmp, args=["--dataset", "synthetic", *common])


def test_reports_each_threshold_for_both_groups(windowed):
    out = load_script("analyze_eye_closures").main(
        [*windowed["args"], "--thresholds", "0.5", "2.0"]
    )

    assert out.name == "eye_closure_thresholds.csv"
    report = pd.read_csv(out)
    assert report["group"].tolist() == ["train+val", "train+val", "test", "test"]
    assert report["threshold_s"].tolist() == [0.5, 2.0, 0.5, 2.0]
    assert (report[["alert_hours", "drowsy_hours"]] > 0).all().all()
    for _, rows in report.groupby("group"):
        # A longer threshold can only be reached by fewer closures.
        assert rows["alert_episodes"].is_monotonic_decreasing
        assert rows["drowsy_episodes"].is_monotonic_decreasing


def test_needs_run_windows_first(tmp_path):
    config = load_config()
    config["paths"]["processed_dir"] = str(tmp_path)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="run_windows"):
        load_script("analyze_eye_closures").main(
            ["--dataset", "nthu_ddd", "--config", str(path)]
        )
