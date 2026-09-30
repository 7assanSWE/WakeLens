"""Choosing and loading the model the device runs.

By default the device runs the Phase 10 *exported* model, and only if the
quantization check passed for it: a drop beyond tolerance blocks deployment
until addressed, as does an export newer than its check.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from drowsiness.config import require, resolve_path
from drowsiness.embedded.export import (
    ExportedModel,
    exported_model_path,
    quantization_check_path,
)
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
        DeploymentBlocked: If the exported model has no passing, up-to-date
            quantization check.
        FileNotFoundError: If required files are missing.
        ValueError: On an unknown source.
    """
    if source not in SOURCES:
        raise ValueError(f"Unknown model source {source!r}; choose from {SOURCES}")
    if source == "trained":
        return load_trained_model(config, dataset, name)

    if name is None:
        comparison = (
            resolve_path(require(config, "paths.reports_dir"))
            / dataset
            / "baseline_comparison.csv"
        )
        if not comparison.is_file():
            raise FileNotFoundError(f"{comparison} not found; run run_train.py first")
        name = choose_best_model(
            pd.read_csv(comparison), require(config, "models.selection_metric")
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
    if model_path.stat().st_mtime > check_path.stat().st_mtime:
        raise DeploymentBlocked(
            f"{model_path.name} is newer than {check_path.name}; re-run "
            "run_quantize_check.py"
        )
    return name, ExportedModel.load(model_path)
