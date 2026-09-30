import importlib.util

import pandas as pd
import pytest
import yaml

from drowsiness.config import PROJECT_ROOT, load_config
from drowsiness.embedded.sequence_export import ExportedSequenceModel

pytest.importorskip("torch")


def load_script(name):
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("nn")
    config = load_config()
    for key in ("processed_dir", "raw_dir", "splits_dir", "reports_dir", "models_dir"):
        config["paths"][key] = str(tmp / key)
    config["paths"]["exported_dir"] = str(tmp / "exported")
    config["windowing"].update(window_s=10, step_s=5)
    config["models"]["logistic_regression"] = {"C": [1.0]}
    config["models"]["random_forest"] = {"n_estimators": [10], "max_depth": [3]}
    config["models"]["xgboost"] = {
        "n_estimators": [10],
        "max_depth": [2],
        "learning_rate": [0.1],
    }
    config["models"]["temporal_nn"].update(width=8, epochs=8, patience=5)
    config["datasets"]["synthetic"] = {
        "labels_path": str(tmp / "raw_dir/synthetic/labels.csv"),
        "sessions_path": str(tmp / "raw_dir/synthetic/sessions.csv"),
    }
    config_path = tmp / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    common = ["--dataset", "synthetic", "--config", str(config_path)]
    load_script("make_synthetic_dataset").main(
        ["--subjects", "12", "--duration-s", "120", "--config", str(config_path)]
    )
    load_script("run_windows").main(common)
    load_script("run_train").main(common)
    decision = load_script("run_train_nn").main(common)
    return dict(tmp=tmp, decision=decision)


def test_network_joins_the_comparison_table(trained):
    reports = trained["tmp"] / "reports_dir" / "synthetic"
    comparison = pd.read_csv(reports / "baseline_comparison.csv")
    assert comparison["model"].tolist()[-1] == "temporal_cnn"
    assert len(comparison) == 7
    row = comparison.set_index("model").loc["temporal_cnn"]
    assert row["rung"] == 6 and 0 <= row["roc_auc"] <= 1
    assert row["n_val"] == comparison.set_index("model").loc["xgboost", "n_val"]
    assert (reports / "temporal_cnn_history.csv").is_file()


def test_decision_and_export_are_written(trained):
    text = trained["decision"].read_text(encoding="utf-8")
    assert "# Model decision (Phase 7)" in text
    assert ("is PROMOTED" in text) != ("is NOT promoted" in text)

    tmp = trained["tmp"]
    exported = ExportedSequenceModel.load(
        tmp / "exported" / "synthetic" / "temporal_cnn.npz"
    )
    assert exported.meta["dtype"] == "int8"
    assert (tmp / "models_dir" / "synthetic" / "temporal_cnn.pt").is_file()
    check = pd.read_csv(tmp / "reports_dir" / "synthetic" / "quantization_check.csv")
    assert "temporal_cnn" in set(check["model"])


def test_rerun_replaces_rows_instead_of_duplicating(trained):
    tmp = trained["tmp"]
    load_script("run_train_nn").main(
        ["--dataset", "synthetic", "--config", str(tmp / "config.yaml")]
    )
    comparison = pd.read_csv(
        tmp / "reports_dir" / "synthetic" / "baseline_comparison.csv"
    )
    assert (comparison["model"] == "temporal_cnn").sum() == 1
