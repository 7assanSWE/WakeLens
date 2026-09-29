"""Config-driven hyperparameter grid search against the validation set.

Every combination is trained on the training split and scored on the
validation split only; the test split is never touched here.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from drowsiness.evaluation.metrics import METRIC_NAMES, full_report
from drowsiness.models.base import WindowClassifier


@dataclass(frozen=True)
class SearchResult:
    """Outcome of a grid search.

    Attributes:
        best_model: The model fitted with ``best_params`` (on training data).
        best_params: The winning hyperparameters.
        best_score: Its validation value of the selection metric.
        trials: One row per combination: hyperparameters plus every
            validation metric from ``full_report``.
    """

    best_model: WindowClassifier
    best_params: dict[str, Any]
    best_score: float
    trials: pd.DataFrame


def param_grid(grid: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Every combination of the grid's values, keys in sorted order.

    ``{"a": [1, 2], "b": ["x"]}`` gives ``[{"a": 1, "b": "x"}, {"a": 2, "b": "x"}]``.

    Raises:
        ValueError: If the grid is empty or any value list is empty or scalar.
    """
    if not grid:
        raise ValueError("Hyperparameter grid is empty")
    keys = sorted(grid)
    for key in keys:
        if isinstance(grid[key], str | bytes) or not isinstance(grid[key], Sequence):
            raise ValueError(f"Grid values for {key!r} must be a list")
        if len(grid[key]) == 0:
            raise ValueError(f"Grid values for {key!r} are empty")
    return [
        dict(zip(keys, combo, strict=True))
        for combo in itertools.product(*(grid[k] for k in keys))
    ]


def grid_search(
    factory: Callable[..., WindowClassifier],
    grid: Mapping[str, Sequence[Any]],
    *,
    seed: int,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    metric: str = "roc_auc",
    threshold: float = 0.5,
) -> SearchResult:
    """Train one model per grid combination and keep the best on validation.

    Args:
        factory: Builds a model from hyperparameters plus ``seed``.
        grid: Hyperparameter name to candidate values.
        seed: Passed to every model.
        X_train: Training features.
        y_train: Training labels.
        X_val: Validation features.
        y_val: Validation labels.
        metric: Validation metric to maximize (one of ``METRIC_NAMES``).
        threshold: Decision threshold for threshold-based metrics.

    Returns:
        The best model (ties go to the first combination in grid order) and
        the per-combination trial table.

    Raises:
        ValueError: On an unknown metric, or if the metric is undefined (NaN)
            on the validation set, e.g. ROC-AUC when only one class is present.
    """
    if metric not in METRIC_NAMES:
        raise ValueError(f"Unknown metric {metric!r}; choose from {METRIC_NAMES}")
    rows = []
    best: tuple[float, WindowClassifier, dict[str, Any]] | None = None
    for params in param_grid(grid):
        model = factory(**params, seed=seed).fit(X_train, y_train)
        report = full_report(y_val, model.predict_scores(X_val), threshold)
        score = report[metric]
        if np.isnan(score):
            raise ValueError(
                f"Validation {metric} is undefined for {params}; "
                "does the validation split contain both classes?"
            )
        rows.append({**params, **report})
        if best is None or score > best[0]:
            best = (score, model, params)
    assert best is not None  # param_grid never returns an empty list
    return SearchResult(
        best_model=best[1],
        best_params=best[2],
        best_score=float(best[0]),
        trials=pd.DataFrame(rows),
    )
