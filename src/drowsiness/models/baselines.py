"""The lower rungs of the model ladder: majority class, EAR threshold, hand rule.

Every learned model must beat these on the validation set to be worth its
complexity.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

import numpy as np
import pandas as pd

from drowsiness.models.base import WindowClassifier, check_xy


def _column(X: pd.DataFrame, name: str) -> np.ndarray:
    values = X[name].to_numpy(dtype=np.float64)
    if np.isnan(values).any():
        raise ValueError(f"Column {name!r} has NaN values; baselines need them all")
    return values


class MajorityClassBaseline(WindowClassifier):
    """Scores every window with the training set's drowsy rate.

    At threshold 0.5 this predicts the majority class for every window, and
    its ROC-AUC is 0.5 by construction: the floor every model must beat.
    """

    name = "majority_class"

    def __init__(self) -> None:
        """Create an unfitted baseline."""
        self.drowsy_rate: float | None = None

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> Self:
        """Record the fraction of drowsy training windows."""
        y = check_xy(X, y)
        self.drowsy_rate = float(y.mean())
        return self

    def predict_scores(self, X: pd.DataFrame) -> np.ndarray:
        """The training drowsy rate for every row."""
        if self.drowsy_rate is None:
            raise RuntimeError("fit() must be called first")
        check_xy(X)
        return np.full(len(X), self.drowsy_rate)

    def params(self) -> dict[str, Any]:
        """The fitted drowsy rate."""
        return {"drowsy_rate": self.drowsy_rate}


class EarThresholdBaseline(WindowClassifier):
    """Drowsy when a single EAR statistic falls below a learned threshold.

    The threshold maximizes Youden's J (recall + specificity - 1) on the
    training windows, among midpoints between consecutive distinct values.
    Scores are ``sigmoid((threshold - x) / scale)``: exactly 0.5 at the
    threshold, rising as EAR drops below it.
    """

    name = "ear_threshold"

    def __init__(self, feature: str = "ear_norm_mean", scale: float = 0.05) -> None:
        """Create an unfitted baseline on ``feature``."""
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        self.feature = feature
        self.scale = scale
        self.threshold: float | None = None

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> Self:
        """Pick the threshold with the best Youden's J on the training data."""
        y = check_xy(X, y)
        if len(np.unique(y)) < 2:
            raise ValueError("EAR threshold needs both classes in training data")
        x = _column(X, self.feature)
        values = np.unique(x)
        candidates = (values[:-1] + values[1:]) / 2 if len(values) > 1 else values
        best_j, best_t = -np.inf, float(candidates[0])
        for t in candidates:
            pred = x < t
            j = pred[y == 1].mean() + (~pred[y == 0]).mean() - 1
            if j > best_j:
                best_j, best_t = j, float(t)
        self.threshold = best_t
        return self

    def predict_scores(self, X: pd.DataFrame) -> np.ndarray:
        """Sigmoid of the distance below the threshold."""
        if self.threshold is None:
            raise RuntimeError("fit() must be called first")
        check_xy(X)
        x = _column(X, self.feature)
        return 1.0 / (1.0 + np.exp((x - self.threshold) / self.scale))

    def params(self) -> dict[str, Any]:
        """Feature, fitted threshold and sigmoid scale."""
        return {
            "feature": self.feature,
            "threshold": self.threshold,
            "scale": self.scale,
        }


# Indicator name -> (statistic, comparison, config key for the threshold).
HAND_RULE_INDICATORS: dict[str, tuple[str, str, str]] = {
    "ear": ("ear_norm_mean", "below", "ear_norm_mean_below"),
    "perclos": ("perclos", "at_least", "perclos_at_least"),
    "closure": ("max_closure_s", "at_least", "max_closure_s_at_least"),
    "yawn": ("mar_delta_max", "at_least", "mar_delta_max_at_least"),
    "nod": ("pitch_var", "at_least", "pitch_var_at_least"),
}


class HandTunedRule(WindowClassifier):
    """Weighted vote of hand-set drowsiness indicators; learns nothing.

    Each indicator fires when its statistic crosses a fixed threshold (low
    EAR, high PERCLOS, a long closure, a yawn, head nodding). The score is
    the weight of the fired indicators over the total weight. Thresholds and
    weights come from ``models.hand_rule`` in the config.
    """

    name = "hand_rule"

    def __init__(
        self, thresholds: Mapping[str, float], weights: Mapping[str, float]
    ) -> None:
        """Create the rule.

        Args:
            thresholds: Config keys from :data:`HAND_RULE_INDICATORS` to values.
            weights: Indicator name to non-negative weight.

        Raises:
            ValueError: On missing thresholds/weights or non-positive total weight.
        """
        missing = [
            k for _, _, k in HAND_RULE_INDICATORS.values() if k not in thresholds
        ]
        missing += [k for k in HAND_RULE_INDICATORS if k not in weights]
        if missing:
            raise ValueError(f"Hand rule is missing settings: {missing}")
        if any(w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
            raise ValueError(f"Weights must be >= 0 with a positive sum: {weights}")
        self.thresholds = dict(thresholds)
        self.weights = {k: float(weights[k]) for k in HAND_RULE_INDICATORS}

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> HandTunedRule:
        """Build from the ``models.hand_rule`` config section."""
        section = dict(config["models"]["hand_rule"])
        weights = section.pop("weights")
        return cls(section, weights)

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> Self:
        """No-op (hand-tuned), but validates the inputs like every other rung."""
        check_xy(X, y)
        return self

    def indicators(self, X: pd.DataFrame) -> pd.DataFrame:
        """Boolean table: which indicators fire for each window."""
        check_xy(X)
        fired = {}
        for name, (stat, op, key) in HAND_RULE_INDICATORS.items():
            x = _column(X, stat)
            t = self.thresholds[key]
            fired[name] = x < t if op == "below" else x >= t
        return pd.DataFrame(fired, index=X.index)

    def predict_scores(self, X: pd.DataFrame) -> np.ndarray:
        """Fired weight over total weight."""
        fired = self.indicators(X).to_numpy(dtype=np.float64)
        w = np.array([self.weights[k] for k in HAND_RULE_INDICATORS])
        return fired @ w / w.sum()

    def params(self) -> dict[str, Any]:
        """Thresholds and weights."""
        return {**self.thresholds, **{f"w_{k}": v for k, v in self.weights.items()}}
