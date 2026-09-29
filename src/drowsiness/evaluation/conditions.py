"""Per-condition evaluation (day/night, glasses, ...) and confound checks.

A gap between conditions only means something if the subsets are comparable.
:func:`condition_confounds` reports who is in each subset and its drowsy
rate, so a day/night gap cannot silently be a subject-mix or base-rate
artifact rather than an effect of lighting.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from drowsiness.evaluation.metrics import full_report
from drowsiness.models.base import MODEL_FEATURES, WindowClassifier


def _labeled(windows_df: pd.DataFrame, condition_col: str) -> pd.DataFrame:
    if condition_col not in windows_df.columns:
        raise ValueError(f"Windows table has no condition column {condition_col!r}")
    mask = windows_df["label"].notna()
    if "usable" in windows_df.columns:
        mask &= windows_df["usable"].astype(bool)
    labeled = windows_df[mask]
    if labeled.empty:
        raise ValueError("No usable labeled windows to evaluate")
    if labeled[condition_col].isna().any():
        raise ValueError(f"Some windows have no {condition_col!r} value")
    return labeled


def evaluate_by_condition(
    model: WindowClassifier,
    windows_df: pd.DataFrame,
    condition_col: str,
    threshold: float = 0.5,
) -> dict[str, dict[str, float]]:
    """Run :func:`full_report` once per value of ``condition_col``.

    Only usable, labeled windows are evaluated. Pass the split to evaluate on
    (normally test); the function does not filter by split.

    Args:
        model: A fitted model.
        windows_df: Windows with ``label``, the model features and
            ``condition_col`` (``usable`` is honored if present).
        condition_col: Session tag to group by, e.g. ``"lighting"``.
        threshold: Decision threshold on the model score.

    Returns:
        ``{condition value: full_report dict}``, values in sorted order.

    Raises:
        ValueError: If the column is missing, has missing values, or no
            windows are usable and labeled.
    """
    labeled = _labeled(windows_df, condition_col)
    results = {}
    for value, part in labeled.groupby(condition_col, sort=True):
        scores = model.predict_scores(part[list(MODEL_FEATURES)])
        results[str(value)] = full_report(
            part["label"].astype(int).to_numpy(), scores, threshold
        )
    return results


def condition_confounds(
    windows_df: pd.DataFrame, condition_col: str, max_rate_gap: float = 0.1
) -> dict[str, Any]:
    """Who is in each condition subset and how balanced its classes are.

    Args:
        windows_df: Windows (usable, labeled ones are counted).
        condition_col: Session tag to group by.
        max_rate_gap: Drowsy-rate difference between subsets above which a
            warning is raised.

    Returns:
        ``per_condition`` (windows, subjects, subject IDs, drowsy rate per
        value), ``shared_subjects`` (subjects present under every value),
        ``drowsy_rate_gap`` (max minus min drowsy rate), and ``warnings``
        (human-readable reasons a between-condition gap may be confounded).
    """
    labeled = _labeled(windows_df, condition_col)
    per_condition: dict[str, dict[str, Any]] = {}
    subject_sets = []
    for value, part in labeled.groupby(condition_col, sort=True):
        subjects = sorted(part["subject_id"].astype(str).unique())
        subject_sets.append(set(subjects))
        per_condition[str(value)] = {
            "windows": len(part),
            "subjects": len(subjects),
            "subject_ids": subjects,
            "drowsy_rate": float((part["label"] == 1).mean()),
        }

    shared = sorted(set.intersection(*subject_sets)) if subject_sets else []
    rates = [c["drowsy_rate"] for c in per_condition.values()]
    rate_gap = float(np.max(rates) - np.min(rates))

    warnings = []
    if len(per_condition) < 2:
        warnings.append(
            f"only one {condition_col} value present; no comparison possible"
        )
    elif not shared:
        warnings.append(
            f"no subject appears under every {condition_col} value: a gap between "
            "conditions may reflect different people, not the condition"
        )
    if rate_gap > max_rate_gap:
        warnings.append(
            f"drowsy rate differs by {rate_gap:.2f} across {condition_col} values: "
            "compare threshold-free metrics (ROC-AUC) or recall/specificity, "
            "not accuracy alone"
        )
    for value, info in per_condition.items():
        if info["drowsy_rate"] in (0.0, 1.0):
            warnings.append(f"{condition_col}={value} has a single class")

    return {
        "condition": condition_col,
        "per_condition": per_condition,
        "shared_subjects": shared,
        "drowsy_rate_gap": rate_gap,
        "warnings": warnings,
    }


def check_targets(
    results: Mapping[str, Mapping[str, float]],
    targets: Mapping[str, float],
    metric: str,
) -> dict[str, dict[str, Any]]:
    """Compare each condition's ``metric`` against its target.

    Returns:
        ``{value: {"metric", "value", "target", "meets_target"}}`` for every
        condition with a target. ``meets_target`` is None when the metric is
        undefined (NaN) for that condition.

    Raises:
        ValueError: If a target names a condition with no results.
    """
    missing = sorted(set(targets) - set(results))
    if missing:
        raise ValueError(f"Targets for conditions with no results: {missing}")
    checks = {}
    for condition, target in targets.items():
        value = float(results[condition][metric])
        checks[condition] = {
            "metric": metric,
            "value": value,
            "target": float(target),
            "meets_target": None if np.isnan(value) else bool(value >= target),
        }
    return checks
