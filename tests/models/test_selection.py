import numpy as np
import pandas as pd
import pytest

from drowsiness.models.base import MODEL_FEATURES, WindowClassifier
from drowsiness.models.classical import logistic_regression
from drowsiness.models.selection import grid_search, param_grid


class NoisyModel(WindowClassifier):
    """Scores = true signal + `noise` * distractor, clipped to [0, 1]."""

    name = "noisy"

    def __init__(self, noise: float, offset: float = 0.0, seed: int = 0):
        self.noise, self.offset, self.seed = noise, offset, seed
        self.fit_calls = 0

    def fit(self, X, y):
        self.fit_calls += 1
        return self

    def predict_scores(self, X):
        raw = X["perclos"] + self.noise * X["pitch_var"] + self.offset
        return np.clip(raw.to_numpy(), 0, 1)


def val_data(n: int = 200):
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], n // 2)
    X = pd.DataFrame(np.zeros((n, len(MODEL_FEATURES))), columns=MODEL_FEATURES)
    X["perclos"] = 0.2 + 0.4 * y  # perfectly separating signal
    X["pitch_var"] = rng.uniform(-1, 1, n)  # distractor
    return X, y


def test_param_grid_hand_checked():
    assert param_grid({"b": ["x", "y"], "a": [1, 2]}) == [
        {"a": 1, "b": "x"},
        {"a": 1, "b": "y"},
        {"a": 2, "b": "x"},
        {"a": 2, "b": "y"},
    ]


@pytest.mark.parametrize(
    "grid, match",
    [({}, "empty"), ({"C": []}, "empty"), ({"C": 1.0}, "list"), ({"C": "abc"}, "list")],
)
def test_param_grid_rejects_bad_grids(grid, match):
    with pytest.raises(ValueError, match=match):
        param_grid(grid)


def test_grid_search_picks_the_best_on_validation():
    X, y = val_data()
    result = grid_search(
        NoisyModel,
        {"noise": [2.0, 0.0, 1.0]},
        seed=0,
        X_train=X,
        y_train=y,
        X_val=X,
        y_val=y,
    )
    assert result.best_params == {"noise": 0.0}
    assert result.best_score == pytest.approx(1.0)
    assert result.trials["noise"].tolist() == [2.0, 0.0, 1.0]  # grid order kept
    assert result.trials["roc_auc"].is_monotonic_increasing is False
    assert {"f1", "pr_auc", "tp"} <= set(result.trials.columns)
    assert result.best_model.fit_calls == 1


def test_ties_go_to_first_combination():
    X, y = val_data()
    # offset shifts scores uniformly: same ranking, same ROC-AUC
    result = grid_search(
        NoisyModel,
        {"noise": [0.0], "offset": [0.0, 0.1]},
        seed=0,
        X_train=X,
        y_train=y,
        X_val=X,
        y_val=y,
    )
    assert result.best_params == {"noise": 0.0, "offset": 0.0}


def test_threshold_metric_selection():
    X, y = val_data()
    # offset 0.5 pushes every score >= 0.5 -> all predicted drowsy -> lower accuracy
    result = grid_search(
        NoisyModel,
        {"noise": [0.0], "offset": [0.5, 0.0]},
        seed=0,
        X_train=X,
        y_train=y,
        X_val=X,
        y_val=y,
        metric="accuracy",
        threshold=0.5,
    )
    assert result.best_params["offset"] == 0.0
    assert result.best_score == pytest.approx(1.0)


def test_single_class_validation_raises():
    X, y = val_data()
    with pytest.raises(ValueError, match="both classes"):
        grid_search(
            NoisyModel,
            {"noise": [0.0]},
            seed=0,
            X_train=X,
            y_train=y,
            X_val=X,
            y_val=np.zeros_like(y),
        )


def test_unknown_metric_raises():
    X, y = val_data()
    with pytest.raises(ValueError, match="Unknown metric"):
        grid_search(
            NoisyModel,
            {"noise": [0.0]},
            seed=0,
            X_train=X,
            y_train=y,
            X_val=X,
            y_val=y,
            metric="auc",
        )


def test_works_with_real_model_factory():
    X, y = val_data()
    result = grid_search(
        logistic_regression,
        {"C": [0.01, 1.0]},
        seed=0,
        X_train=X,
        y_train=y,
        X_val=X,
        y_val=y,
    )
    assert result.best_params["C"] in (0.01, 1.0)
    assert len(result.trials) == 2
