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
