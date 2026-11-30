"""Small synthetic windows tables for the CV and evaluation tests."""

import numpy as np
import pandas as pd

from drowsiness.models.base import MODEL_FEATURES


def make_windows(
    n_subjects=8, windows_per_session=12, seed=0, prefix="s", step_ms=5000, **tags
):
    """Two sessions per subject (alert, drowsy); drowsy windows shift EAR/PERCLOS.

    ``tags`` are per-subject condition values: callables of the subject index.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_subjects):
        for session, label in (("alert", 0), ("drowsy", 1)):
            for k in range(windows_per_session):
                features = {f: rng.normal() for f in MODEL_FEATURES}
                features["ear_norm_mean"] = 1.0 - 0.3 * label + rng.normal(0, 0.1)
                features["perclos"] = 0.05 + 0.3 * label + rng.normal(0, 0.05)
                rows.append(
                    {
                        "subject_id": f"{prefix}{i:02d}",
                        "session_id": session,
                        "window_index": k,
                        "start_ms": k * step_ms,
                        "end_ms": k * step_ms + 30000,
                        **{name: fn(i) for name, fn in tags.items()},
                        **features,
                        "label": label,
                        "usable": True,
                    }
                )
    table = pd.DataFrame(rows)
    table["label"] = table["label"].astype("Int64")
    return table


def fast_config(config):
    """Shrink grids and resamples so CV tests run in seconds."""
    config["models"]["logistic_regression"] = {"C": [0.1, 1.0]}
    config["models"]["random_forest"] = {"n_estimators": [20], "max_depth": [3]}
    config["models"]["xgboost"] = {
        "n_estimators": [20],
        "max_depth": [2],
        "learning_rate": [0.3],
    }
    config["cv"].update(bootstrap_n=50, inner_folds=3, outer_folds=4)
    return config
