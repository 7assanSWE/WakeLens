import importlib.util

import pandas as pd
import pytest
import yaml

from drowsiness.config import PROJECT_ROOT, load_config
from drowsiness.embedded.export import ExportedModel


def load_script(name):
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("export")
    config = load_config()
    for key in ("processed_dir", "raw_dir", "splits_dir", "reports_dir", "models_dir"):
        config["paths"][key] = str(tmp / key)
    config["paths"]["exported_dir"] = str(tmp / "exported")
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
    common = ["--dataset", "synthetic", "--config", str(config_path)]
    load_script("make_synthetic_dataset").main(
        ["--subjects", "12", "--duration-s", "120", "--config", str(config_path)]
    )
    load_script("run_windows").main(common)
    load_script("run_train").main(common)
    return dict(tmp=tmp, common=common)


def test_export_writes_every_rung(trained):
    paths = load_script("run_export").main(trained["common"])
    assert sorted(p.stem for p in paths) == sorted(
        [
            "majority_class",
            "ear_threshold",
            "hand_rule",
            "logistic_regression",
            "random_forest",
            "xgboost",
        ]
    )
    assert ExportedModel.load(paths[0]).meta["dtype"] == "float32"


def test_quantize_check_reports_pre_and_post_side_by_side(trained):
    load_script("run_export").main(trained["common"])
    out = load_script("run_quantize_check").main(trained["common"])

    report = pd.read_csv(out).set_index("model")
    assert len(report) == 6
    for column in ("accuracy_pre", "accuracy_post", "accuracy_delta", "roc_auc_delta"):
        assert column in report.columns
    assert report["passes"].all()
    assert report["export_sha256"].str.len().eq(64).all()
    assert (report["max_abs_score_diff"] < 1e-3).all()


def test_quantize_check_keeps_rows_it_does_not_own(trained):
    load_script("run_export").main(trained["common"])
    out = load_script("run_quantize_check").main(trained["common"])
    report = pd.read_csv(out)
    other = {"model": "temporal_cnn", "dtype": "int8", "passes": True}
    pd.concat([report, pd.DataFrame([other])]).to_csv(out, index=False)

    load_script("run_quantize_check").main(trained["common"])
    report = pd.read_csv(out).set_index("model")
    assert len(report) == 7
    assert report.loc["temporal_cnn", "dtype"] == "int8"


def test_check_without_exports_raises(trained, tmp_path):
    config = yaml.safe_load(
        (trained["tmp"] / "config.yaml").read_text(encoding="utf-8")
    )
    config["paths"]["exported_dir"] = str(tmp_path / "empty")
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="run_export"):
        load_script("run_quantize_check").main(
            ["--dataset", "synthetic", "--config", str(path)]
        )
