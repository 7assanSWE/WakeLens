import math

import numpy as np
import pandas as pd
import pytest

from drowsiness.evaluation.bootstrap import subject_bootstrap


def predictions(per_subject_correct):
    """Each subject: 10 windows, 5 drowsy; ``k`` of them predicted right."""
    rows = []
    for s, correct in enumerate(per_subject_correct):
        for k in range(10):
            label = int(k < 5)
            pred = label if k < correct else 1 - label
            rows.append(
                {
                    "subject_id": f"p{s}",
                    "label": label,
                    "pred": pred,
                    "score": 0.4 * label + 0.3 + 0.01 * k,
                }
            )
    return pd.DataFrame(rows)


def test_interval_brackets_point_and_is_deterministic():
    preds = predictions([10, 8, 6, 9, 7])
    a = subject_bootstrap(preds, n_boot=300, seed=3, ranking_boot=50)
    b = subject_bootstrap(preds, n_boot=300, seed=3, ranking_boot=50)
    assert a == b
    lo, hi = a["accuracy"]
    assert lo <= 0.8 <= hi
    assert lo < hi
    assert set(a) >= {"balanced_accuracy", "recall", "roc_auc", "pr_auc"}


def test_resamples_subjects_not_windows():
    # Every subject is perfect or useless: subject-level resampling swings
    # accuracy between 0 and 1; window-level resampling would barely move it.
    preds = predictions([10, 0, 10, 0, 10, 0, 10, 0])
    lo, hi = subject_bootstrap(preds, n_boot=500, seed=0, ranking_boot=0)["accuracy"]
    assert hi - lo > 0.4


def test_single_subject_has_no_interval():
    ci = subject_bootstrap(predictions([7]), n_boot=10, seed=0)
    assert all(math.isnan(lo) and math.isnan(hi) for lo, hi in ci.values())


def test_validates_input():
    with pytest.raises(ValueError, match="missing columns"):
        subject_bootstrap(pd.DataFrame({"label": [1]}), n_boot=2, seed=0)
    with pytest.raises(ValueError, match="No predictions"):
        subject_bootstrap(
            pd.DataFrame(columns=["subject_id", "label", "pred"]), n_boot=2, seed=0
        )


def test_undefined_metric_gives_nan_interval():
    preds = predictions([5, 5, 5])
    preds["label"] = 0  # no drowsy windows: recall undefined everywhere
    preds["pred"] = np.zeros(len(preds), dtype=int)
    ci = subject_bootstrap(preds, n_boot=20, seed=0, ranking_boot=0)
    assert all(math.isnan(v) for v in ci["recall"])
    assert ci["accuracy"] == (1.0, 1.0)
