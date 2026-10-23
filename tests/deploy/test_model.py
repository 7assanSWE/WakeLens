import os

import joblib
import numpy as np
import pandas as pd
import pytest

from drowsiness.config import load_config
from drowsiness.deploy.model import (
    DeploymentBlocked,
    ModelSwitch,
    load_deploy_model,
    load_device_model,
)
from drowsiness.embedded.export import ExportedModel, file_sha256, save_exported
from drowsiness.models.base import MODEL_FEATURES
from drowsiness.models.baselines import MajorityClassBaseline


@pytest.fixture
def setup(tmp_path):
    config = load_config()
    config["paths"].update(
        reports_dir=str(tmp_path / "reports"),
        models_dir=str(tmp_path / "models"),
        exported_dir=str(tmp_path / "exported"),
    )
    reports = tmp_path / "reports" / "ds"
    reports.mkdir(parents=True)
    model = MajorityClassBaseline().fit(
        pd.DataFrame(np.zeros((4, len(MODEL_FEATURES))), columns=MODEL_FEATURES),
        np.array([1, 0, 0, 0]),
    )
    (tmp_path / "models" / "ds").mkdir(parents=True)
    joblib.dump(model, tmp_path / "models" / "ds" / "majority_class.joblib")
    pd.DataFrame({"rung": [0], "model": ["majority_class"], "roc_auc": [0.5]}).to_csv(
        reports / "baseline_comparison.csv", index=False
    )
    export = save_exported(
        model,
        tmp_path / "exported" / "ds" / "majority_class.npz",
        name="majority_class",
    )
    check = reports / "quantization_check.csv"

    def write_check(passes=True, failing="", sha=None):
        pd.DataFrame(
            {
                "model": ["majority_class"],
                "passes": [passes],
                "failing_metrics": [failing],
                "export_sha256": [file_sha256(export) if sha is None else sha],
            }
        ).to_csv(check, index=False)

    return dict(config=config, write_check=write_check, export=export, check=check)


def test_exported_model_loads_when_its_check_passed(setup):
    setup["write_check"](passes=True)
    name, model = load_deploy_model(setup["config"], "ds")
    assert name == "majority_class"
    assert isinstance(model, ExportedModel)


def test_missing_check_blocks(setup):
    with pytest.raises(DeploymentBlocked, match="run_quantize_check"):
        load_deploy_model(setup["config"], "ds")


def test_failed_check_blocks(setup):
    setup["write_check"](passes=False, failing="accuracy")
    with pytest.raises(DeploymentBlocked, match="failed the quantization check"):
        load_deploy_model(setup["config"], "ds")


def test_export_changed_after_its_check_blocks(setup):
    setup["write_check"](passes=True)
    with setup["export"].open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(DeploymentBlocked, match="changed since"):
        load_deploy_model(setup["config"], "ds")


def test_file_dates_do_not_matter(setup):
    # A git clone or copy gives files new dates; identical contents must pass.
    setup["write_check"](passes=True)
    future = setup["check"].stat().st_mtime + 1000
    os.utime(setup["export"], (future, future))
    assert load_deploy_model(setup["config"], "ds")[0] == "majority_class"


def test_check_without_checksum_blocks(setup):
    setup["write_check"](passes=True, sha="")
    with pytest.raises(DeploymentBlocked, match="no checksum"):
        load_deploy_model(setup["config"], "ds")


def test_trained_source_bypasses_the_gate(setup):
    name, model = load_deploy_model(setup["config"], "ds", source="trained")
    assert isinstance(model, MajorityClassBaseline)


def test_unknown_source_raises(setup):
    with pytest.raises(ValueError, match="source"):
        load_deploy_model(setup["config"], "ds", source="cloud")


def test_model_the_decision_rejected_is_blocked(setup, tmp_path):
    setup["write_check"](passes=True)
    comparison = tmp_path / "reports" / "ds" / "baseline_comparison.csv"
    pd.DataFrame(
        {
            "rung": [0, 6],
            "model": ["majority_class", "temporal_cnn"],
            "roc_auc": [0.5, 0.9],
            "deployable": [True, False],
        }
    ).to_csv(comparison, index=False)
    # Default choice skips the rejected network; asking for it by name is refused.
    assert load_deploy_model(setup["config"], "ds")[0] == "majority_class"
    with pytest.raises(DeploymentBlocked, match="not promoted"):
        load_deploy_model(setup["config"], "ds", "temporal_cnn")
    with pytest.raises(ValueError, match="export only"):
        load_deploy_model(setup["config"], "ds", "temporal_cnn", source="trained")


def test_promoted_temporal_network_loads_as_a_sequence_model(setup, tmp_path):
    from drowsiness.embedded.sequence_export import (
        ExportedSequenceModel,
        save_sequence_export,
    )

    rng = np.random.default_rng(0)
    arrays = {"mean": np.zeros(6), "std": np.ones(6)}
    for layer, shape in {
        "conv1": (4, 6, 5),
        "conv2": (8, 4, 5),
        "conv3": (8, 8, 5),
        "head": (1, 8),
    }.items():
        arrays[f"{layer}_weight"] = rng.normal(size=shape)
        arrays[f"{layer}_bias"] = np.zeros(shape[0])
    export = save_sequence_export(
        arrays,
        tmp_path / "exported" / "ds" / "temporal_cnn.npz",
        name="temporal_cnn",
        sample_hz=10,
    )
    reports = tmp_path / "reports" / "ds"
    pd.DataFrame(
        {"rung": [6], "model": ["temporal_cnn"], "roc_auc": [0.9], "deployable": [True]}
    ).to_csv(reports / "baseline_comparison.csv", index=False)
    pd.DataFrame(
        {
            "model": ["temporal_cnn"],
            "passes": [True],
            "failing_metrics": [""],
            "export_sha256": [file_sha256(export)],
        }
    ).to_csv(setup["check"], index=False)

    name, model = load_deploy_model(setup["config"], "ds")
    assert name == "temporal_cnn"
    assert isinstance(model, ExportedSequenceModel) and model.needs_sequence


def test_switch_routes_dark_windows_to_the_night_model():
    day, night = MajorityClassBaseline(), MajorityClassBaseline()
    switch = ModelSwitch(("d", day), ("n", night), cut=80.0)
    assert switch.choose(30.0) == ("night", night)
    assert switch.choose(80.0) == ("day", day)
    assert switch.route(float("nan")) == "day"
    assert switch.name == "d | night: n"
    with pytest.raises(ValueError, match="cut"):
        ModelSwitch(("d", day), ("n", night), cut=0.0)


def test_device_model_is_a_switch_only_when_enabled(setup):
    setup["write_check"](passes=True)
    config = setup["config"]
    config["deploy"]["switch"].update(night_dataset="ds", brightness_cut=50.0)

    name, model = load_device_model(config, "ds")
    assert isinstance(model, ModelSwitch) and model.cut == 50.0
    assert name == "majority_class | night: majority_class"

    config["deploy"]["switch"]["enabled"] = False
    name, model = load_device_model(config, "ds")
    assert name == "majority_class" and isinstance(model, ExportedModel)


def test_switch_night_model_must_pass_the_deploy_gate(setup):
    setup["write_check"](passes=True)
    config = setup["config"]
    config["deploy"]["switch"]["night_dataset"] = "missing"
    with pytest.raises(FileNotFoundError):
        load_device_model(config, "ds")
