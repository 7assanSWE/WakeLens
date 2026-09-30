"""Compare an exported (quantized) model with the original it came from."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from drowsiness.evaluation.metrics import full_report
from drowsiness.models.base import WindowClassifier


def quantization_check(
    original: WindowClassifier,
    exported: WindowClassifier,
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    threshold: float,
    metrics: Sequence[str],
    max_drop: float,
) -> dict[str, Any]:
    """Score both models on the same windows and compare.

    Returns:
        ``<metric>_pre``, ``<metric>_post`` and ``<metric>_delta`` (post minus
        pre) for each metric, ``max_abs_score_diff``, ``decisions_changed``
        (windows whose thresholded decision differs), ``n``, and ``passes``:
        True when no metric drops by more than ``max_drop`` (a metric that is
        undefined before and after is ignored).
    """
    pre_scores = original.predict_scores(X)
    post_scores = exported.predict_scores(X)
    pre = full_report(y, pre_scores, threshold)
    post = full_report(y, post_scores, threshold)
    row: dict[str, Any] = {"n": int(len(y))}
    failing = []
    for metric in metrics:
        delta = post[metric] - pre[metric]
        row[f"{metric}_pre"] = pre[metric]
        row[f"{metric}_post"] = post[metric]
        row[f"{metric}_delta"] = delta
        undefined_both = np.isnan(pre[metric]) and np.isnan(post[metric])
        if not undefined_both and not delta >= -max_drop:
            failing.append(metric)
    row["max_abs_score_diff"] = float(np.max(np.abs(post_scores - pre_scores)))
    row["decisions_changed"] = int(
        np.sum((post_scores >= threshold) != (pre_scores >= threshold))
    )
    row["max_drop_allowed"] = max_drop
    row["failing_metrics"] = ",".join(failing)
    row["passes"] = not failing
    return row
