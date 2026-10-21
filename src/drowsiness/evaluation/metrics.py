"""Binary classification metrics for drowsy (1) vs alert (0) windows.

Undefined ratios (e.g. precision with no positive predictions, ROC-AUC with a
single class present) are reported as ``NaN``, never silently as 0 or 1.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

METRIC_NAMES: tuple[str, ...] = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "macro_f1",
    "fpr",
    "fnr",
    "roc_auc",
    "pr_auc",
)
COUNT_NAMES: tuple[str, ...] = ("tp", "fp", "tn", "fn")


def _check_labels(y_true: np.ndarray) -> np.ndarray:
    y = np.asarray(y_true)
    if y.ndim != 1 or y.size == 0:
        raise ValueError(f"y_true must be a non-empty 1-D array, got {y.shape}")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError(f"y_true must contain only 0 and 1, got {np.unique(y)}")
    return y.astype(int)


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den else float("nan")


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """True/false positives/negatives, with drowsy (1) as the positive class.

    Raises:
        ValueError: On non-binary or mismatched inputs.
    """
    y = _check_labels(y_true)
    p = _check_labels(y_pred)
    if y.shape != p.shape:
        raise ValueError(f"Shape mismatch: {y.shape} vs {p.shape}")
    return {
        "tp": int(np.sum((y == 1) & (p == 1))),
        "fp": int(np.sum((y == 0) & (p == 1))),
        "tn": int(np.sum((y == 0) & (p == 0))),
        "fn": int(np.sum((y == 1) & (p == 0))),
    }


def threshold_metrics(counts: dict[str, int]) -> dict[str, float]:
    """Every threshold metric from counts.

    Balanced accuracy is the mean of recall and specificity; macro-F1 the
    mean of the drowsy and alert classes' F1. Both are NaN when a class is
    absent, since one of their halves is then undefined.
    """
    tp, fp, tn, fn = (counts[k] for k in COUNT_NAMES)
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    specificity = _ratio(tn, tn + fp)
    f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    f1_alert = _ratio(2 * tn, 2 * tn + fn + fp)
    return {
        "accuracy": _ratio(tp + tn, tp + fp + tn + fn),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "macro_f1": (f1 + f1_alert) / 2,
        "fpr": _ratio(fp, fp + tn),
        "fnr": _ratio(fn, fn + tp),
    }


def ranking_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """ROC-AUC and PR-AUC (average precision); NaN if only one class is present.

    Raises:
        ValueError: On mismatched shapes or non-finite scores.
    """
    y = _check_labels(y_true)
    s = np.asarray(y_score, dtype=np.float64)
    if s.shape != y.shape:
        raise ValueError(f"Shape mismatch: {y.shape} vs {s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError("y_score contains non-finite values")
    if len(np.unique(y)) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan")}
    return {
        "roc_auc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
    }


def full_report(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Every metric in one dict: counts, :data:`METRIC_NAMES`, sizes.

    A window is predicted drowsy when ``y_score >= threshold``.

    Args:
        y_true: True labels (1 drowsy, 0 alert).
        y_score: Drowsiness scores, higher = more drowsy.
        threshold: Decision threshold on the score.

    Returns:
        ``tp, fp, tn, fn``, every metric in :data:`METRIC_NAMES`, plus
        ``n`` (windows), ``positives`` (drowsy windows) and ``threshold``.
    """
    s = np.asarray(y_score, dtype=np.float64)
    report = report_from_predictions(y_true, s, (s >= threshold).astype(int))
    report["threshold"] = float(threshold)
    return report


def report_from_predictions(
    y_true: np.ndarray, y_score: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Like :func:`full_report`, for predictions already thresholded.

    Use when rows were thresholded differently, e.g. pooled out-of-fold
    predictions where each cross-validation fold tuned its own threshold.

    Returns:
        Counts, :data:`METRIC_NAMES`, ``n`` and ``positives``.
    """
    y = _check_labels(y_true)
    ranking = ranking_metrics(y, y_score)  # validates shape and finiteness
    counts = confusion_counts(y, np.asarray(y_pred))
    report: dict[str, float] = {**counts, **threshold_metrics(counts), **ranking}
    report.update(n=int(y.size), positives=int(y.sum()))
    return report
