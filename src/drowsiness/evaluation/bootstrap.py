"""Confidence intervals by resampling subjects, not windows.

Consecutive windows overlap (30 s windows every 5 s share 25 s) and windows
of one person are strongly correlated, so resampling windows would give
intervals far too narrow. Resampling whole subjects with replacement asks
the right question: how much would the metric move with a different set of
people?
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from drowsiness.evaluation.metrics import ranking_metrics, threshold_metrics

THRESHOLD_CI_METRICS: tuple[str, ...] = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "macro_f1",
)
RANKING_CI_METRICS: tuple[str, ...] = ("roc_auc", "pr_auc")


def _per_subject_counts(
    predictions: pd.DataFrame,
) -> tuple[list[str], np.ndarray]:
    y = predictions["label"].astype(int).to_numpy()
    p = predictions["pred"].astype(int).to_numpy()
    table = pd.DataFrame(
        {
            "subject_id": predictions["subject_id"].astype(str).to_numpy(),
            "tp": (y == 1) & (p == 1),
            "fp": (y == 0) & (p == 1),
            "tn": (y == 0) & (p == 0),
            "fn": (y == 1) & (p == 0),
        }
    )
    counts = table.groupby("subject_id")[["tp", "fp", "tn", "fn"]].sum()
    return list(counts.index), counts.to_numpy(dtype=np.int64)


def subject_bootstrap(
    predictions: pd.DataFrame,
    *,
    n_boot: int,
    seed: int,
    ci: float = 0.95,
    metrics: Sequence[str] = THRESHOLD_CI_METRICS,
    ranking_boot: int | None = 500,
) -> dict[str, tuple[float, float]]:
    """Percentile intervals for metrics over resampled subjects.

    Args:
        predictions: One row per labeled window: ``subject_id``, ``label``
            (0/1), ``pred`` (0/1) and ``score``.
        n_boot: Resamples for the threshold metrics (vectorized, cheap).
        seed: Seed for the resampling.
        ci: Interval coverage, e.g. 0.95.
        metrics: Threshold metrics to report (subset of
            :data:`THRESHOLD_CI_METRICS`).
        ranking_boot: Resamples for ROC-AUC / PR-AUC (each one re-ranks
            every window, so fewer); 0 or None skips them.

    Returns:
        ``{metric: (low, high)}``; ``(nan, nan)`` when there are fewer than
        two subjects or the metric is undefined in most resamples.

    Raises:
        ValueError: If ``predictions`` is empty or lacks a column.
    """
    missing = {"subject_id", "label", "pred"} - set(predictions.columns)
    if missing:
        raise ValueError(f"predictions are missing columns: {sorted(missing)}")
    if predictions.empty:
        raise ValueError("No predictions to bootstrap")
    nan = (float("nan"), float("nan"))
    subjects, counts = _per_subject_counts(predictions)
    wanted_ranking = ranking_boot and "score" in predictions.columns
    if len(subjects) < 2:
        out = {m: nan for m in metrics}
        if wanted_ranking:
            out.update({m: nan for m in RANKING_CI_METRICS})
        return out

    rng = np.random.default_rng(seed)
    alpha = (1 - ci) / 2
    draws = rng.integers(0, len(subjects), size=(n_boot, len(subjects)))
    # Sum each resample's subjects' counts: (n_boot, 4).
    totals = counts[draws].sum(axis=1)
    values: dict[str, list[float]] = {m: [] for m in metrics}
    for tp, fp, tn, fn in totals:
        result = threshold_metrics({"tp": tp, "fp": fp, "tn": tn, "fn": fn})
        for m in metrics:
            values[m].append(result[m])

    if wanted_ranking:
        rows_by_subject = {
            s: idx
            for s, idx in predictions.groupby(
                predictions["subject_id"].astype(str)
            ).indices.items()
        }
        y = predictions["label"].astype(int).to_numpy()
        score = predictions["score"].to_numpy(dtype=np.float64)
        values.update({m: [] for m in RANKING_CI_METRICS})
        for draw in draws[:ranking_boot]:
            idx = np.concatenate([rows_by_subject[subjects[i]] for i in draw])
            result = ranking_metrics(y[idx], score[idx])
            for m in RANKING_CI_METRICS:
                values[m].append(result[m])

    intervals = {}
    for m, vals in values.items():
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[~np.isnan(arr)]
        if arr.size < len(vals) / 2:
            intervals[m] = nan
        else:
            intervals[m] = (
                float(np.quantile(arr, alpha)),
                float(np.quantile(arr, 1 - alpha)),
            )
    return intervals
