"""Choosing and loading the model the device runs.

By default the device runs the Phase 10 *exported* model, and only if the
quantization check passed for it: a drop beyond tolerance blocks deployment
until addressed, as does an export whose checksum differs from the checked one.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from drowsiness.config import require, resolve_path
from drowsiness.embedded.export import (
    ExportedModel,
    exported_model_path,
    file_sha256,
    quantization_check_path,
)
from drowsiness.embedded.sequence_export import ExportedSequenceModel
from drowsiness.models.base import WindowClassifier
from drowsiness.models.ladder import choose_best_model, load_trained_model

SOURCES = ("exported", "trained")


class DeploymentBlocked(RuntimeError):
    """The requested exported model may not be deployed."""


def load_deploy_model(
    config: dict[str, Any],
    dataset: str,
    name: str | None = None,
    source: str = "exported",
) -> tuple[str, WindowClassifier]:
    """Load the model to run on the device.

    Args:
        config: Loaded config.
        dataset: Dataset the model was trained on.
        name: Rung name; default: the best on validation.
        source: ``exported`` (numpy export, gated by the quantization check)
            or ``trained`` (the original joblib model; development only).

    Returns:
        ``(name, model)``.

    Raises:
        DeploymentBlocked: If the exported model has no passing quantization
            check for exactly this file (by SHA-256).
        FileNotFoundError: If required files are missing.
        ValueError: On an unknown source.
    """
    if source not in SOURCES:
        raise ValueError(f"Unknown model source {source!r}; choose from {SOURCES}")
    if source == "trained":
        if name == "temporal_cnn":
            raise ValueError("The temporal network runs from its export only")
        return load_trained_model(config, dataset, name)

    comparison_path = (
        resolve_path(require(config, "paths.reports_dir"))
        / dataset
        / "baseline_comparison.csv"
    )
    if not comparison_path.is_file():
        raise FileNotFoundError(f"{comparison_path} not found; run run_train.py first")
    comparison = pd.read_csv(comparison_path)
    if name is None:
        name = choose_best_model(comparison, require(config, "models.selection_metric"))
    rows = comparison[comparison["model"] == name]
    if (
        "deployable" in rows.columns
        and len(rows)
        and rows["deployable"].notna().all()
        and not rows["deployable"].astype(bool).all()
    ):
        raise DeploymentBlocked(
            f"{name} was not promoted (see model_decision.md); it may not be deployed"
        )
    model_path = exported_model_path(config, dataset, name)
    if not model_path.is_file():
        raise FileNotFoundError(f"{model_path} not found; run run_export.py first")
    check_path = quantization_check_path(config, dataset)
    if not check_path.is_file():
        raise DeploymentBlocked(
            f"No quantization check for {dataset}; run run_quantize_check.py first"
        )
    checks = pd.read_csv(check_path).set_index("model")
    if name not in checks.index:
        raise DeploymentBlocked(
            f"{name} is missing from {check_path}; re-run the check"
        )
    row = checks.loc[name]
    if not bool(row["passes"]):
        raise DeploymentBlocked(
            f"{name} failed the quantization check ({row['failing_metrics']}); "
            "fix the export before deploying"
        )
    # Compare contents, not file dates: dates change on every clone or copy.
    recorded = row.get("export_sha256") if "export_sha256" in checks.columns else None
    if not isinstance(recorded, str) or not recorded:
        raise DeploymentBlocked(
            f"{check_path.name} has no checksum for {name}; re-run "
            "run_quantize_check.py"
        )
    if file_sha256(model_path) != recorded:
        raise DeploymentBlocked(
            f"{model_path.name} changed since its quantization check; re-run "
            "run_quantize_check.py"
        )
    with np.load(model_path, allow_pickle=False) as data:
        kind = json.loads(str(data["meta"]))["kind"]
    if kind == "temporal_cnn":
        return name, ExportedSequenceModel.load(model_path)
    return name, ExportedModel.load(model_path)
