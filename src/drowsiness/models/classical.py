"""Classical learned models on the window summary statistics.

Thin wrappers that give scikit-learn / XGBoost estimators the
:class:`WindowClassifier` interface. All are seeded, weight the classes to
balance them, and read only :data:`LEARNED_FEATURES` (no head pose).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from drowsiness.models.base import LEARNED_FEATURES, WindowClassifier, check_xy


class SklearnWindowClassifier(WindowClassifier):
    """Adapts an estimator with ``fit``/``predict_proba`` to the ladder interface."""

    input_features = LEARNED_FEATURES

    def __init__(
        self,
        name: str,
        estimator: ClassifierMixin | Pipeline,
        hyperparams: dict[str, Any],
    ) -> None:
        """Wrap ``estimator``; ``hyperparams`` are recorded for reports."""
        self.name = name
        self.estimator = estimator
        self.hyperparams = dict(hyperparams)
        self._fitted = False

    def _features(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[list(self.input_features)].astype(np.float64)

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> Self:
        """Fit on the model features, optionally weighting each row.

        Raises:
            ValueError: If only one class is present, a feature has no
                non-missing value in the training data, or the weights do
                not match the rows.
        """
        y = check_xy(X, y)
        if len(np.unique(y)) < 2:
            raise ValueError(f"{self.name} needs both classes in training data")
        features = self._features(X)
        empty = [c for c in features.columns if features[c].isna().all()]
        if empty:
            raise ValueError(f"Features with no values in training data: {empty}")
        self._prepare(y)
        fit_params = {}
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=np.float64)
            if sample_weight.shape != y.shape:
                raise ValueError(
                    f"sample_weight shape {sample_weight.shape} does not match "
                    f"{y.shape} labels"
                )
            # A pipeline routes the weights to its final estimator by name.
            key = (
                f"{self.estimator.steps[-1][0]}__sample_weight"
                if isinstance(self.estimator, Pipeline)
                else "sample_weight"
            )
            fit_params[key] = sample_weight
        self.estimator.fit(features, y, **fit_params)
        self._fitted = True
        return self

    def _prepare(self, y: np.ndarray) -> None:
        """Hook for label-dependent settings before fitting."""

    def predict_scores(self, X: pd.DataFrame) -> np.ndarray:
        """Predicted probability of the drowsy class."""
        if not self._fitted:
            raise RuntimeError("fit() must be called first")
        check_xy(X)
        return self.estimator.predict_proba(self._features(X))[:, 1]

    def params(self) -> dict[str, Any]:
        """The hyperparameters this model was built with."""
        return dict(self.hyperparams)


class XGBoostWindowClassifier(SklearnWindowClassifier):
    """XGBoost with ``scale_pos_weight`` set from the training class ratio."""

    def _prepare(self, y: np.ndarray) -> None:
        positives = int(y.sum())
        self.estimator.set_params(scale_pos_weight=(len(y) - positives) / positives)


def logistic_regression(*, C: float, seed: int) -> SklearnWindowClassifier:
    """Median-impute, standardize, then L2 logistic regression (strength ``1/C``)."""
    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            C=C, class_weight="balanced", max_iter=5000, random_state=seed
        ),
    )
    return SklearnWindowClassifier("logistic_regression", pipeline, {"C": C})


def random_forest(
    *, n_estimators: int, max_depth: int | None, seed: int
) -> SklearnWindowClassifier:
    """Median-impute, then a class-balanced random forest."""
    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight="balanced",
            random_state=seed,
            # Single-threaded: parallel tree averaging sums in varying order,
            # which breaks bit-exact reproducibility of scores.
            n_jobs=1,
        ),
    )
    return SklearnWindowClassifier(
        "random_forest",
        pipeline,
        {"n_estimators": n_estimators, "max_depth": max_depth},
    )


def xgboost(
    *, n_estimators: int, max_depth: int, learning_rate: float, seed: int
) -> XGBoostWindowClassifier:
    """Gradient-boosted trees; missing values are handled natively."""
    estimator = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=seed,
        eval_metric="logloss",
        n_jobs=-1,
    )
    return XGBoostWindowClassifier(
        "xgboost",
        estimator,
        {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
        },
    )


# Config section name under ``models`` -> factory taking hyperparams + seed.
MODEL_FACTORIES: dict[str, Callable[..., SklearnWindowClassifier]] = {
    "logistic_regression": logistic_regression,
    "random_forest": random_forest,
    "xgboost": xgboost,
}
