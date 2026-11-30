import numpy as np
import pandas as pd
import pytest

from drowsiness.config import load_config
from drowsiness.embedded.export import ExportedModel, export_model, save_exported
from drowsiness.models.base import LEARNED_FEATURES, MODEL_FEATURES, WindowClassifier
from drowsiness.models.baselines import (
    EarThresholdBaseline,
    HandTunedRule,
    MajorityClassBaseline,
)
from drowsiness.models.classical import logistic_regression, random_forest, xgboost


def data(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.4).astype(int)
    X = pd.DataFrame(rng.normal(size=(n, len(MODEL_FEATURES))), columns=MODEL_FEATURES)
    X["ear_norm_mean"] = 1.0 - 0.3 * y + rng.normal(0, 0.1, n)
    X["perclos"] = np.clip(0.05 + 0.3 * y + rng.normal(0, 0.1, n), 0, 1)
    X["max_closure_s"] = np.abs(rng.normal(0.5 + y, 0.5))
    X.loc[rng.random(n) < 0.15, "blink_rate"] = np.nan  # missing statistics
    X.loc[rng.random(n) < 0.05, "mar_delta_max"] = np.nan
    return X, y


MODELS = {
    "majority_class": lambda: MajorityClassBaseline(),
    "ear_threshold": lambda: EarThresholdBaseline(),
    "hand_rule": lambda: HandTunedRule.from_config(load_config()),
    "logistic_regression": lambda: logistic_regression(C=1.0, seed=0),
    "random_forest": lambda: random_forest(n_estimators=25, max_depth=6, seed=0),
    "xgboost": lambda: xgboost(n_estimators=30, max_depth=3, learning_rate=0.2, seed=0),
}


def fitted(name: str) -> WindowClassifier:
    X, y = data(300, seed=1)
    return MODELS[name]().fit(X, y)


def no_nan(X: pd.DataFrame) -> pd.DataFrame:
    return X.fillna(0.0)


@pytest.mark.parametrize("name", list(MODELS))
def test_float64_export_reproduces_the_model(tmp_path, name):
    model = fitted(name)
    X, _ = data(200, seed=2)
    if name in ("ear_threshold", "hand_rule"):
        X = no_nan(X)  # these baselines require complete statistics
    path = save_exported(model, tmp_path / f"{name}.npz", name=name, dtype="float64")

    exported = ExportedModel.load(path)

    # XGBoost itself accumulates and returns float32 probabilities (~6e-8 off
    # an exact float64 sum); every other rung must match to float64 precision.
    atol = 1e-6 if name == "xgboost" else 1e-9
    np.testing.assert_allclose(
        exported.predict_scores(X), model.predict_scores(X), rtol=0, atol=atol
    )
    assert exported.name == name


@pytest.mark.parametrize("name", list(MODELS))
def test_float32_export_stays_close(tmp_path, name):
    model = fitted(name)
    X, _ = data(200, seed=3)
    if name in ("ear_threshold", "hand_rule"):
        X = no_nan(X)
    exported = ExportedModel.load(save_exported(model, tmp_path / "m.npz", name=name))

    original = model.predict_scores(X)
    scores = exported.predict_scores(X)
    assert np.max(np.abs(scores - original)) < 1e-3
    assert np.mean((scores >= 0.5) == (original >= 0.5)) >= 0.99


def test_xgboost_missing_values_follow_the_learned_default_direction(tmp_path):
    model = fitted("xgboost")
    X, _ = data(50, seed=4)
    X.loc[:, "perclos"] = np.nan  # a heavily used feature, entirely missing
    exported = ExportedModel.load(
        save_exported(model, tmp_path / "x.npz", name="xgboost", dtype="float64")
    )
    np.testing.assert_allclose(
        exported.predict_scores(X), model.predict_scores(X), rtol=0, atol=1e-6
    )


def test_export_kinds_and_file_contents(tmp_path):
    assert export_model(fitted("logistic_regression"))[0] == "logistic"
    assert export_model(fitted("random_forest"))[0] == "forest"
    assert export_model(fitted("xgboost"))[0] == "xgboost"
    path = save_exported(
        fitted("random_forest"), tmp_path / "rf.npz", name="random_forest"
    )
    with np.load(path) as data_:
        assert data_["threshold"].dtype == np.float32
        assert data_["left"].dtype == np.int64


def test_export_records_the_features_each_model_reads(tmp_path):
    lr = ExportedModel.load(
        save_exported(fitted("logistic_regression"), tmp_path / "lr.npz", name="lr")
    )
    rule = ExportedModel.load(
        save_exported(fitted("hand_rule"), tmp_path / "rule.npz", name="rule")
    )
    assert lr.meta["features"] == list(LEARNED_FEATURES)
    assert rule.meta["features"] == list(MODEL_FEATURES)


def test_exported_models_are_frozen_and_validated(tmp_path):
    exported = ExportedModel.load(
        save_exported(fitted("majority_class"), tmp_path / "m.npz", name="m")
    )
    with pytest.raises(NotImplementedError):
        exported.fit(*data(10, seed=0))
    with pytest.raises(FileNotFoundError):
        ExportedModel.load(tmp_path / "nope.npz")
    with pytest.raises(TypeError, match="export"):
        export_model(object())
    meta = dict(exported.meta, features=["not_a_feature"])
    with pytest.raises(ValueError, match="unknown features"):
        ExportedModel(meta, exported.arrays)


def test_single_window_predict(tmp_path):
    model = fitted("logistic_regression")
    exported = ExportedModel.load(
        save_exported(model, tmp_path / "lr.npz", name="lr", dtype="float64")
    )
    window = data(1, seed=9)[0].iloc[0].to_dict()
    assert exported.predict(window) == pytest.approx(model.predict(window), abs=1e-9)
