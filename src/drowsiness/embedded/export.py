"""Export trained models to a numpy-only format for the target board.

scikit-learn and XGBoost models don't need TFLite: each rung is reduced to
plain arrays (weights, tree nodes, thresholds) saved in one ``.npz`` file,
and :class:`ExportedModel` evaluates them with numpy alone. The board then
needs neither scikit-learn nor XGBoost.

Parameters are stored as float32 (``dtype``), halving their size; that is
the "quantization" for these models, and run_quantize_check.py measures its
effect before a model may be deployed. INT8 post-training quantization is
for a neural network (Phase 7), which this module does not handle.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd

from drowsiness.config import require, resolve_path
from drowsiness.models.base import MODEL_FEATURES, WindowClassifier, check_xy
from drowsiness.models.baselines import (
    HAND_RULE_INDICATORS,
    EarThresholdBaseline,
    HandTunedRule,
    MajorityClassBaseline,
)
from drowsiness.models.classical import SklearnWindowClassifier, XGBoostWindowClassifier

FORMAT_VERSION = 1


def exported_model_path(config: dict[str, Any], dataset: str, name: str) -> Path:
    """``<paths.exported_dir>/<dataset>/<name>.npz``."""
    return resolve_path(require(config, "paths.exported_dir")) / dataset / f"{name}.npz"


def file_sha256(path: str | Path) -> str:
    """Hex SHA-256 of a file (ties an export to the check that approved it)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantization_check_path(config: dict[str, Any], dataset: str) -> Path:
    """``<paths.reports_dir>/<dataset>/quantization_check.csv``."""
    return (
        resolve_path(require(config, "paths.reports_dir"))
        / dataset
        / "quantization_check.csv"
    )


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _flatten_trees(trees: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate per-tree node arrays, offsetting child indices."""
    offsets, parts = [], {k: [] for k in trees[0]}
    start = 0
    for tree in trees:
        offsets.append(start)
        for key, values in tree.items():
            if key in ("left", "right"):
                values = np.where(values >= 0, values + start, -1)
            parts[key].append(values)
        start += len(tree["left"])
    flat = {key: np.concatenate(values) for key, values in parts.items()}
    flat["roots"] = np.array(offsets, dtype=np.int64)
    return flat


def _forest_arrays(model: SklearnWindowClassifier) -> dict[str, np.ndarray]:
    imputer, forest = model.estimator[0], model.estimator[-1]
    trees = []
    for estimator in forest.estimators_:
        t = estimator.tree_
        value = t.value[:, 0, :]
        trees.append(
            {
                "left": t.children_left.astype(np.int64),
                "right": t.children_right.astype(np.int64),
                "feature": t.feature.astype(np.int64),
                "threshold": t.threshold,
                "leaf": value[:, 1] / value.sum(axis=1),
            }
        )
    return {"medians": imputer.statistics_, **_flatten_trees(trees)}


def _xgboost_arrays(model: XGBoostWindowClassifier) -> dict[str, np.ndarray]:
    raw = json.loads(model.estimator.get_booster().save_raw("json"))
    learner = raw["learner"]
    if learner["objective"]["name"] != "binary:logistic":
        raise ValueError(
            f"Unsupported XGBoost objective {learner['objective']['name']}"
        )
    if learner.get("feature_names") and learner["feature_names"] != list(
        model.input_features
    ):
        raise ValueError("XGBoost model was trained on a different feature order")
    base_score = float(learner["learner_model_param"]["base_score"].strip("[]"))
    trees = []
    for tree in learner["gradient_booster"]["model"]["trees"]:
        left = np.array(tree["left_children"], dtype=np.int64)
        trees.append(
            {
                "left": left,
                "right": np.array(tree["right_children"], dtype=np.int64),
                "feature": np.array(tree["split_indices"], dtype=np.int64),
                "threshold": np.array(tree["split_conditions"], dtype=np.float64),
                "default_left": np.array(tree["default_left"], dtype=bool),
                # Leaves store their weight in split_conditions.
                "leaf": np.where(left < 0, tree["split_conditions"], 0.0),
            }
        )
    flat = _flatten_trees(trees)
    flat["base_margin"] = np.array([np.log(base_score / (1 - base_score))])
    return flat


def export_model(
    model: WindowClassifier,
) -> tuple[str, dict[str, Any], dict[str, np.ndarray]]:
    """Reduce a fitted ladder model to ``(kind, scalars, arrays)``.

    Raises:
        TypeError: For a model type this exporter does not know.
    """
    if isinstance(model, MajorityClassBaseline):
        return "constant", {"value": model.drowsy_rate}, {}
    if isinstance(model, EarThresholdBaseline):
        return (
            "ear_threshold",
            {
                "feature": MODEL_FEATURES.index(model.feature),
                "threshold": model.threshold,
                "scale": model.scale,
            },
            {},
        )
    if isinstance(model, HandTunedRule):
        stats, ops, thresholds, weights = [], [], [], []
        for name, (stat, op, key) in HAND_RULE_INDICATORS.items():
            stats.append(MODEL_FEATURES.index(stat))
            ops.append(0 if op == "below" else 1)
            thresholds.append(model.thresholds[key])
            weights.append(model.weights[name])
        return (
            "hand_rule",
            {},
            {
                "feature": np.array(stats),
                "op_at_least": np.array(ops, dtype=bool),
                "threshold": np.array(thresholds),
                "weight": np.array(weights),
            },
        )
    if isinstance(model, XGBoostWindowClassifier):
        return "xgboost", {}, _xgboost_arrays(model)
    if isinstance(model, SklearnWindowClassifier):
        if model.name == "logistic_regression":
            imputer, scaler, lr = model.estimator
            return (
                "logistic",
                {"intercept": float(lr.intercept_[0])},
                {
                    "medians": imputer.statistics_,
                    "mean": scaler.mean_,
                    "scale": scaler.scale_,
                    "coef": lr.coef_[0],
                },
            )
        if model.name == "random_forest":
            return "forest", {}, _forest_arrays(model)
    raise TypeError(f"Don't know how to export {type(model).__name__}")


def save_exported(
    model: WindowClassifier, path: str | Path, *, name: str, dtype: str = "float32"
) -> Path:
    """Export ``model`` to ``path`` (.npz); float arrays are cast to ``dtype``."""
    kind, scalars, arrays = export_model(model)
    meta = {
        "format_version": FORMAT_VERSION,
        "name": name,
        "kind": kind,
        "features": list(model.input_features),
        "dtype": dtype,
        "scalars": scalars,
    }
    cast = {
        k: v.astype(dtype) if np.issubdtype(v.dtype, np.floating) else v
        for k, v in arrays.items()
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, meta=np.array(json.dumps(meta)), **cast)
    return path


def _walk(
    x: np.ndarray,
    arrays: dict[str, np.ndarray],
    *,
    go_left: Any,  # noqa: ANN401
) -> np.ndarray:
    """Leaf value per (sample, tree): shape (n_samples, n_trees)."""
    left, right = arrays["left"], arrays["right"]
    feature, leaf = arrays["feature"], arrays["leaf"]
    node = np.tile(arrays["roots"], (len(x), 1))
    rows = np.arange(len(x))[:, None]
    while True:
        internal = left[node] >= 0
        if not internal.any():
            return leaf[node]
        f = np.where(internal, feature[node], 0)
        value = x[rows, f]
        nxt = np.where(go_left(value, node), left[node], right[node])
        node = np.where(internal, nxt, node)


class ExportedModel(WindowClassifier):
    """Numpy-only inference for an exported model (the on-device classifier)."""

    def __init__(self, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
        """Wrap loaded metadata and arrays (use :meth:`load`)."""
        if meta.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"Unsupported export format {meta.get('format_version')}")
        unknown = set(meta["features"]) - set(MODEL_FEATURES)
        if unknown:
            raise ValueError(f"Exported model uses unknown features: {sorted(unknown)}")
        self.meta, self.arrays = meta, arrays
        self.name = meta["name"]

    @classmethod
    def load(cls, path: str | Path) -> ExportedModel:
        """Load an exported ``.npz``.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Exported model not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            arrays = {k: data[k] for k in data.files if k != "meta"}
        return cls(meta, arrays)

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> Self:
        """Exported models are fixed; refitting is an error."""
        raise NotImplementedError("Exported models cannot be refit")

    def params(self) -> dict[str, Any]:
        """Kind, dtype and scalars."""
        return {
            "kind": self.meta["kind"],
            "dtype": self.meta["dtype"],
            **self.meta["scalars"],
        }

    def predict_scores(self, X: pd.DataFrame) -> np.ndarray:
        """Drowsiness score per row, computed with numpy only."""
        check_xy(X)
        x = X[self.meta["features"]].to_numpy(dtype=np.float64)
        a, s, kind = self.arrays, self.meta["scalars"], self.meta["kind"]
        if kind == "constant":
            return np.full(len(x), s["value"])
        if kind == "ear_threshold":
            values = x[:, s["feature"]]
            if np.isnan(values).any():
                raise ValueError("ear_threshold model needs ear_norm_mean")
            return _sigmoid((s["threshold"] - values) / s["scale"])
        if kind == "hand_rule":
            values = x[:, a["feature"]]
            if np.isnan(values).any():
                raise ValueError("hand_rule model needs every indicator statistic")
            fired = np.where(
                a["op_at_least"], values >= a["threshold"], values < a["threshold"]
            )
            return fired @ a["weight"] / a["weight"].sum()
        if kind == "logistic":
            x = np.where(np.isnan(x), a["medians"], x)
            z = ((x - a["mean"]) / a["scale"]) @ a["coef"] + s["intercept"]
            return _sigmoid(z)
        if kind == "forest":
            # scikit-learn trees compare float32 features with <= threshold.
            x = np.where(np.isnan(x), a["medians"], x).astype(np.float32)
            leaves = _walk(x, a, go_left=lambda v, n: v <= a["threshold"][n])
            return leaves.mean(axis=1)
        if kind == "xgboost":
            x = x.astype(np.float32)

            def go_left(v: np.ndarray, n: np.ndarray) -> np.ndarray:
                return np.where(
                    np.isnan(v), a["default_left"][n], v < a["threshold"][n]
                )

            leaves = _walk(x, a, go_left=go_left)
            return _sigmoid(a["base_margin"][0] + leaves.sum(axis=1))
        raise ValueError(f"Unknown exported model kind {kind!r}")
