import os

import joblib
import numpy as np
import pandas as pd
import pytest

from drowsiness.config import load_config
from drowsiness.deploy.model import DeploymentBlocked, load_deploy_model
from drowsiness.embedded.export import ExportedModel, save_exported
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

    def write_check(passes=True, failing=""):
        pd.DataFrame(
            {
                "model": ["majority_class"],
                "passes": [passes],
                "failing_metrics": [failing],
            }
        ).to_csv(check, index=False)
        later = export.stat().st_mtime + 10
        os.utime(check, (later, later))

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


def test_export_newer_than_check_blocks(setup):
    setup["write_check"](passes=True)
    newer = setup["check"].stat().st_mtime + 10
    os.utime(setup["export"], (newer, newer))
    with pytest.raises(DeploymentBlocked, match="newer"):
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
        {"model": ["temporal_cnn"], "passes": [True], "failing_metrics": [""]}
    ).to_csv(setup["check"], index=False)
    later = export.stat().st_mtime + 10
    os.utime(setup["check"], (later, later))

    name, model = load_deploy_model(setup["config"], "ds")
    assert name == "temporal_cnn"
    assert isinstance(model, ExportedSequenceModel) and model.needs_sequence
