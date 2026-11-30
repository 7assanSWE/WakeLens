"""Common interface for every rung of the model ladder."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, Self

import numpy as np
import pandas as pd

from drowsiness.windowing.windows import STAT_NAMES

# Window statistics used as model inputs. The valid/held fractions describe
# data quality, not drowsiness, and are left out so no model can learn
# dataset artifacts (e.g. more face dropouts in drowsy recordings).
MODEL_FEATURES: tuple[str, ...] = tuple(
    name for name in STAT_NAMES if name not in ("valid_fraction", "held_fraction")
)

# Head-pose statistics left out of the learned models. On NTHU-DDD they are
# shortcuts, not drowsiness: the "alert" recordings are scripted with talking
# and looking around (yaw/roll variance ~35-40) while drowsy ones keep the head
# still (~1-2), so a still, attentive driver scored as drowsy; and the mean
# angles encode where the dataset's camera sat (about -24 deg yaw). The rule
# baselines still see them (the hand rule's nod indicator uses pitch_var).
HEAD_POSE_FEATURES: tuple[str, ...] = (
    "yaw_mean",
    "yaw_var",
    "pitch_mean",
    "pitch_var",
    "roll_mean",
    "roll_var",
)
LEARNED_FEATURES: tuple[str, ...] = tuple(
    name for name in MODEL_FEATURES if name not in HEAD_POSE_FEATURES
)


def check_xy(X: pd.DataFrame, y: np.ndarray | None = None) -> np.ndarray | None:
    """Validate a feature table (and labels, if given) for fit/score.

    Raises:
        ValueError: On an empty table, missing feature columns, or labels
            that are not 0/1 or do not match the table length.
    """
    if len(X) == 0:
        raise ValueError("Feature table is empty")
    missing = [c for c in MODEL_FEATURES if c not in X.columns]
    if missing:
        raise ValueError(f"Feature table is missing columns: {missing}")
    if y is None:
        return None
    y = np.asarray(y)
    if y.shape != (len(X),):
        raise ValueError(f"Labels shape {y.shape} does not match {len(X)} rows")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError(f"Labels must be 0/1, got {np.unique(y)}")
    return y.astype(int)


class WindowClassifier(ABC):
    """A model that scores windows for drowsiness.

    Scores are probability-like values in ``[0, 1]`` (higher = more drowsy),
    so every rung can be thresholded and ranked by the same evaluation code.
    """

    name: str = "window_classifier"
    input_features: tuple[str, ...] = MODEL_FEATURES  # columns the model reads

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> Self:
        """Fit on training windows (``X`` has :data:`MODEL_FEATURES`).

        ``sample_weight`` (one per row) is honored by the learned models and
        ignored by the baselines, which have nothing to weigh.
        """

    @abstractmethod
    def predict_scores(self, X: pd.DataFrame) -> np.ndarray:
        """Drowsiness score in ``[0, 1]`` for every row of ``X``."""

    def predict(self, window: Mapping[str, float]) -> float:
        """Drowsiness score for a single window's statistics."""
        return float(self.predict_scores(pd.DataFrame([dict(window)]))[0])

    def params(self) -> dict[str, Any]:
        """Hyperparameters and fitted values worth reporting."""
        return {}
