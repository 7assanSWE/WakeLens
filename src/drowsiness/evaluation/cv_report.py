"""Summaries of out-of-fold predictions: per rung, per condition, per alert.

Every function here reads the predictions table of
:func:`drowsiness.models.cv.run_cv` (or a holdout scored the same way) and
reports metrics with subject-bootstrap confidence intervals, so a figure
such as "day accuracy 0.81" always comes with how many people it rests on
and how far it could move with different people.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from drowsiness.evaluation.bootstrap import subject_bootstrap
from drowsiness.evaluation.episodes import (
    WindowAlertPolicy,
    replay_predictions,
    summarize_alerts,
)
from drowsiness.evaluation.metrics import report_from_predictions


def labeled_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Rows with a label (``label`` as int)."""
    part = predictions[predictions["label"].notna()].copy()
    part["label"] = part["label"].astype(int)
    return part


def metrics_with_ci(
    predictions: pd.DataFrame, *, n_boot: int, seed: int, ci: float
) -> dict[str, Any]:
    """Pooled metrics plus ``<metric>_lo`` / ``<metric>_hi`` intervals.

    Raises:
        ValueError: If no prediction has a label.
    """
    labeled = labeled_predictions(predictions)
    if labeled.empty:
        raise ValueError("No labeled predictions to summarize")
    report: dict[str, Any] = report_from_predictions(
        labeled["label"].to_numpy(),
        labeled["score"].to_numpy(),
        labeled["pred"].to_numpy(),
    )
    report["subjects"] = labeled["subject_id"].nunique()
    report["drowsy_rate"] = float(labeled["label"].mean())
    for metric, (lo, hi) in subject_bootstrap(
        labeled, n_boot=n_boot, seed=seed, ci=ci
    ).items():
        report[f"{metric}_lo"] = lo
        report[f"{metric}_hi"] = hi
    return report


def alert_metrics(
    predictions: pd.DataFrame, policy: WindowAlertPolicy, step_s: float
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replay every session; per-session rows and their totals."""
    sessions = replay_predictions(predictions, policy, step_s)
    return sessions, summarize_alerts(sessions)


def rung_summary(
    predictions: pd.DataFrame,
    *,
    policy: WindowAlertPolicy,
    step_s: float,
    n_boot: int,
    seed: int,
    ci: float,
) -> pd.DataFrame:
    """One row per rung: pooled metrics, intervals and alert-level results."""
    rows = []
    for rung, part in predictions.groupby("rung", sort=False):
        _, alerts = alert_metrics(part, policy, step_s)
        rows.append(
            {
                "rung": rung,
                **metrics_with_ci(part, n_boot=n_boot, seed=seed, ci=ci),
                **{f"alert_{k}": v for k, v in alerts.items()},
            }
        )
    return pd.DataFrame(rows)


def choose_rung(summary: pd.DataFrame, metric: str) -> str:
    """Best rung by pooled cross-validated ``metric``, never the majority floor.

    Raises:
        ValueError: If no candidate has a defined value.
    """
    candidates = summary[summary["rung"] != "majority_class"].dropna(subset=[metric])
    if candidates.empty:
        raise ValueError(f"No rung has a defined cross-validated {metric}")
    return str(candidates.sort_values(metric, ascending=False).iloc[0]["rung"])


def condition_summary(
    predictions: pd.DataFrame,
    column: str,
    *,
    targets: Mapping[str, float],
    target_metric: str,
    n_boot: int,
    seed: int,
    ci: float,
) -> pd.DataFrame:
    """Metrics per condition value, with intervals and target checks.

    ``meets_target`` compares the point estimate; ``meets_target_at_ci_low``
    the interval's lower bound, the stricter claim that the target holds
    for people like these, not just for the ones measured.

    Raises:
        ValueError: If the condition column is missing.
    """
    if column not in predictions.columns:
        raise ValueError(f"Predictions have no condition column {column!r}")
    labeled = labeled_predictions(predictions)
    rows = []
    for value, part in labeled.groupby(column, sort=True):
        report = metrics_with_ci(part, n_boot=n_boot, seed=seed, ci=ci)
        target = targets.get(str(value))
        point = report[target_metric]
        low = report.get(f"{target_metric}_lo", float("nan"))
        rows.append(
            {
                "condition_column": column,
                "condition": str(value),
                **report,
                "target_metric": target_metric,
                "target": target,
                "meets_target": (
                    None if target is None or np.isnan(point) else bool(point >= target)
                ),
                "meets_target_at_ci_low": (
                    None if target is None or np.isnan(low) else bool(low >= target)
                ),
            }
        )
    return pd.DataFrame(rows)
