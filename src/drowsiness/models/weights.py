"""Per-window training weights that stop long sessions or big sources dominating.

Windows are not independent examples: a subject with ten long recordings
contributes many more windows than one with a single short recording, and a
large dataset many more than a small one. Weighting keeps the model from
learning mostly the people (or the source) with the most footage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WEIGHTING_SCHEMES: tuple[str, ...] = ("none", "subject", "source_subject")


def sample_weights(windows: pd.DataFrame, scheme: str) -> np.ndarray | None:
    """Training weight per window row, normalized to mean 1.

    Args:
        windows: Training windows (``subject_id``; ``source`` for
            ``source_subject``).
        scheme: ``none`` (None: every window counts once), ``subject``
            (every subject weighs the same in total) or ``source_subject``
            (every source weighs the same, then every subject within it).

    Raises:
        ValueError: On an unknown scheme, or ``source_subject`` without a
            ``source`` column.
    """
    if scheme not in WEIGHTING_SCHEMES:
        raise ValueError(f"Unknown weighting {scheme!r}; choose {WEIGHTING_SCHEMES}")
    if scheme == "none" or windows.empty:
        return None
    subjects = windows["subject_id"].astype(str)
    weights = 1.0 / subjects.map(subjects.value_counts()).to_numpy(dtype=np.float64)
    if scheme == "source_subject":
        if "source" not in windows.columns:
            raise ValueError("source_subject weighting needs a 'source' column")
        per_source = windows.groupby("source")["subject_id"].nunique()
        weights /= windows["source"].map(per_source).to_numpy(dtype=np.float64)
    return weights * len(weights) / weights.sum()
