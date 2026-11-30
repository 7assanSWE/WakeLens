import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from drowsiness.models.base import HEAD_POSE_FEATURES, MODEL_FEATURES
from drowsiness.models.classical import (
    MODEL_FACTORIES,
    logistic_regression,
    random_forest,
    xgboost,
)

SEED = 0
BUILDERS = {
    "logistic_regression": lambda: logistic_regression(C=1.0, seed=SEED),
    "random_forest": lambda: random_forest(n_estimators=50, max_depth=5, seed=SEED),
    "xgboost": lambda: xgboost(
        n_estimators=50, max_depth=3, learning_rate=0.1, seed=SEED
    ),
}


def separable(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Drowsy windows have lower EAR and higher PERCLOS; ~30% drowsy; some NaN."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    X = pd.DataFrame(rng.normal(size=(n, len(MODEL_FEATURES))), columns=MODEL_FEATURES)
    X["ear_norm_mean"] = 1.0 - 0.3 * y + rng.normal(0, 0.05, n)
    X["perclos"] = 0.05 + 0.3 * y + rng.normal(0, 0.05, n)
    X.loc[rng.random(n) < 0.1, "blink_rate"] = np.nan  # occasional missing stat
    return X, y


@pytest.mark.parametrize("name", list(BUILDERS))
def test_model_learns_a_separable_problem(name):
    X_train, y_train = separable(300, seed=1)
    X_val, y_val = separable(200, seed=2)

    model = BUILDERS[name]().fit(X_train, y_train)
    scores = model.predict_scores(X_val)

    assert model.name == name
    assert scores.shape == (200,)
    assert np.all((scores >= 0) & (scores <= 1))
    assert roc_auc_score(y_val, scores) > 0.95


@pytest.mark.parametrize("name", list(BUILDERS))
def test_same_seed_is_deterministic(name):
    X, y = separable(200, seed=3)
    a = BUILDERS[name]().fit(X, y).predict_scores(X)
    b = BUILDERS[name]().fit(X, y).predict_scores(X)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("name", list(BUILDERS))
def test_predict_single_window_matches_batch(name):
    X, y = separable(100, seed=4)
    model = BUILDERS[name]().fit(X, y)
    assert model.predict(X.iloc[5].to_dict()) == pytest.approx(
        model.predict_scores(X)[5]
    )


def test_ignores_non_feature_columns():
    X, y = separable(100, seed=5)
    model = logistic_regression(C=1.0, seed=SEED).fit(X, y)
    with_extra = X.assign(valid_fraction=0.0, subject_id="s01")
    np.testing.assert_array_equal(
        model.predict_scores(with_extra), model.predict_scores(X)
    )


@pytest.mark.parametrize("name", list(BUILDERS))
def test_learned_models_ignore_head_pose(name):
    X, y = separable(100, seed=6)
    model = BUILDERS[name]().fit(X, y)
    moved = X.assign(**{f: X[f] * 50 + 30 for f in HEAD_POSE_FEATURES})
    np.testing.assert_array_equal(model.predict_scores(moved), model.predict_scores(X))


def test_xgboost_balances_classes_from_training_labels():
    X, y = separable(200, seed=6)
    model = xgboost(n_estimators=5, max_depth=2, learning_rate=0.1, seed=SEED).fit(X, y)
    expected = (y == 0).sum() / (y == 1).sum()
    assert model.estimator.get_params()["scale_pos_weight"] == pytest.approx(expected)


def test_params_are_reported():
    assert random_forest(n_estimators=10, max_depth=None, seed=0).params() == {
        "n_estimators": 10,
        "max_depth": None,
    }


def test_rejects_single_class_and_empty_feature():
    X, y = separable(50, seed=7)
    with pytest.raises(ValueError, match="both classes"):
        logistic_regression(C=1.0, seed=SEED).fit(X, np.zeros(50, int))
    with pytest.raises(ValueError, match="no values"):
        logistic_regression(C=1.0, seed=SEED).fit(X.assign(blink_rate=np.nan), y)


def test_unfitted_raises():
    X, _ = separable(10, seed=8)
    with pytest.raises(RuntimeError, match="fit"):
        random_forest(n_estimators=5, max_depth=2, seed=0).predict_scores(X)


def test_factories_match_config_sections():
    from drowsiness.config import load_config

    assert set(MODEL_FACTORIES) <= set(load_config()["models"])
