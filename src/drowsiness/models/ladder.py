"""Train every rung of the model ladder and compare them on validation.

All rungs see the same training windows, are scored on the same validation
windows with the same :func:`full_report`, and share one decision threshold,
so the comparison is fair. The test split is never read here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd

from drowsiness.config import require, resolve_path
from drowsiness.datasets.split import LeakageError
from drowsiness.evaluation.metrics import full_report
from drowsiness.models.base import MODEL_FEATURES, WindowClassifier
from drowsiness.models.baselines import (
    EarThresholdBaseline,
    HandTunedRule,
    MajorityClassBaseline,
)
from drowsiness.models.classical import MODEL_FACTORIES
from drowsiness.models.selection import grid_search

# Rung order, simplest first.
LADDER: tuple[str, ...] = (
    "majority_class",
    "ear_threshold",
    "hand_rule",
    *MODEL_FACTORIES,
)


@dataclass(frozen=True)
class LadderResult:
    """Outcome of training the ladder.

    Attributes:
        comparison: One row per rung: model, params, sizes, validation metrics.
        trials: Every grid-search combination with its validation metrics.
        models: Fitted model per rung (best hyperparameters for searched rungs).
    """

    comparison: pd.DataFrame
    trials: pd.DataFrame
    models: dict[str, WindowClassifier]


def trainable_windows(windows: pd.DataFrame, split: str) -> pd.DataFrame:
    """Usable, labeled windows of one split."""
    mask = (windows["split"] == split) & windows["usable"] & windows["label"].notna()
    return windows[mask]


def _xy(part: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    return part[list(MODEL_FEATURES)], part["label"].astype(int).to_numpy()


def train_ladder(windows: pd.DataFrame, config: dict[str, Any]) -> LadderResult:
    """Fit every rung on the training split and evaluate it on validation.

    Args:
        windows: Windows table with ``split``, ``usable``, ``label`` and the
            model feature columns.
        config: Loaded config (``seed``, ``models``, ``evaluation``).

    Raises:
        LeakageError: If any subject has windows in more than one split.
        ValueError: If the training or validation split has no usable
            labeled windows.
    """
    per_subject = windows.groupby("subject_id")["split"].nunique()
    if (per_subject > 1).any():
        raise LeakageError(
            f"Subjects in several splits: {sorted(per_subject[per_subject > 1].index)}"
        )
    train, val = trainable_windows(windows, "train"), trainable_windows(windows, "val")
    for name, part in (("train", train), ("val", val)):
        if part.empty:
            raise ValueError(f"No usable labeled windows in the {name} split")
    X_train, y_train = _xy(train)
    X_val, y_val = _xy(val)

    seed = require(config, "seed")
    threshold = require(config, "evaluation.threshold")
    metric = require(config, "models.selection_metric")

    models: dict[str, WindowClassifier] = {
        "majority_class": MajorityClassBaseline().fit(X_train, y_train),
        "ear_threshold": EarThresholdBaseline().fit(X_train, y_train),
        "hand_rule": HandTunedRule.from_config(config).fit(X_train, y_train),
    }
    trials = []
    for name, factory in MODEL_FACTORIES.items():
        result = grid_search(
            factory,
            require(config, f"models.{name}"),
            seed=seed,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            metric=metric,
            threshold=threshold,
        )
        models[name] = result.best_model
        trials.append(result.trials.assign(model=name))

    sizes = {
        "n_train": len(train),
        "n_val": len(val),
        "train_subjects": train["subject_id"].nunique(),
        "val_subjects": val["subject_id"].nunique(),
    }
    rows = [
        {
            "rung": rung,
            "model": name,
            "deployable": True,
            "params": json.dumps(models[name].params(), sort_keys=True),
            **sizes,
            **full_report(y_val, models[name].predict_scores(X_val), threshold),
        }
        for rung, name in enumerate(LADDER)
    ]
    trial_table = pd.concat(trials, ignore_index=True)
    trial_table = trial_table[["model", *[c for c in trial_table if c != "model"]]]
    return LadderResult(pd.DataFrame(rows), trial_table, models)


def choose_best_model(comparison: pd.DataFrame, metric: str) -> str:
    """Best deployable rung by validation ``metric``; ties go to the simpler rung.

    If the table has a ``deployable`` column, rows marked False are skipped.

    Raises:
        ValueError: If no rung has a defined value for ``metric``.
    """
    candidates = comparison.dropna(subset=[metric])
    if "deployable" in candidates.columns:
        # Rungs a model decision rejected (e.g. an unpromoted network) never win.
        candidates = candidates[candidates["deployable"].fillna(True).astype(bool)]
    ranked = candidates.sort_values([metric, "rung"], ascending=[False, True])
    if ranked.empty:
        raise ValueError(f"No model has a defined validation {metric}")
    return str(ranked.iloc[0]["model"])


def load_trained_model(
    config: dict[str, Any], dataset: str, name: str | None = None
) -> tuple[str, WindowClassifier]:
    """Load a model saved by run_train.py.

    Args:
        config: Loaded config (``paths``, ``models.selection_metric``).
        dataset: Dataset the model was trained on.
        name: Rung name; default: the best on validation per
            ``<reports_dir>/<dataset>/baseline_comparison.csv``.

    Returns:
        ``(name, model)``.

    Raises:
        FileNotFoundError: If the comparison table or model file is missing.
    """
    if name is None:
        comparison_path = (
            resolve_path(require(config, "paths.reports_dir"))
            / dataset
            / "baseline_comparison.csv"
        )
        if not comparison_path.is_file():
            raise FileNotFoundError(
                f"{comparison_path} not found; run run_train.py first"
            )
        name = choose_best_model(
            pd.read_csv(comparison_path), require(config, "models.selection_metric")
        )
    model_path = (
        resolve_path(require(config, "paths.models_dir")) / dataset / f"{name}.joblib"
    )
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file {model_path} not found")
    return name, joblib.load(model_path)
