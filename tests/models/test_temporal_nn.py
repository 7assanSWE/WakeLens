import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

pytest.importorskip("torch")

from drowsiness.models.temporal_nn import TemporalClassifier  # noqa: E402

STEPS, CHANNELS = 40, 6


def sequences(n: int, seed: int):
    """Drowsy sequences contain a long eye closure (channel 0 dips) somewhere."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype(int)
    x = rng.normal(0, 0.05, size=(n, STEPS, CHANNELS)).astype(np.float32)
    x[:, :, 0] += 1.0  # ear_norm ~ 1
    x[:, :, -1] = 1.0  # measured
    for i in np.flatnonzero(y):
        start = rng.integers(0, STEPS - 10)
        x[i, start : start + 10, 0] = 0.2  # closure, at a random time
    return x, y


def small(**kwargs):
    defaults = dict(width=8, epochs=25, patience=10, seed=0)
    return TemporalClassifier(**{**defaults, **kwargs})


def test_learns_a_temporal_pattern():
    X_train, y_train = sequences(200, seed=1)
    X_val, y_val = sequences(80, seed=2)
    X_test, y_test = sequences(80, seed=3)

    model = small().fit(X_train, y_train, X_val, y_val)
    scores = model.predict_sequences(X_test)

    assert scores.shape == (80,)
    assert np.all((scores >= 0) & (scores <= 1))
    assert roc_auc_score(y_test, scores) > 0.95
    assert model.best_epoch is not None
    assert model.history[model.best_epoch - 1]["val_roc_auc"] == max(
        h["val_roc_auc"] for h in model.history
    )


def test_same_seed_same_model():
    X, y = sequences(100, seed=4)
    Xv, yv = sequences(40, seed=5)
    a = small().fit(X, y, Xv, yv).predict_sequences(Xv)
    b = small().fit(X, y, Xv, yv).predict_sequences(Xv)
    np.testing.assert_array_equal(a, b)


def test_measured_flag_is_not_standardized():
    X, y = sequences(60, seed=6)
    model = small(epochs=1).fit(X, y, X, y)
    z = model._standardize(X)
    np.testing.assert_array_equal(z[..., -1], X[..., -1])


def test_invalid_use_raises():
    X, y = sequences(20, seed=7)
    with pytest.raises(RuntimeError, match="fit"):
        small().predict_sequences(X)
    with pytest.raises(ValueError, match="both classes"):
        small().fit(X, np.zeros(20), X, y)
    with pytest.raises(ValueError, match="sequences"):
        small().fit(X[:, :, 0], y, X, y)


def test_export_arrays_hold_every_weight():
    X, y = sequences(40, seed=8)
    arrays = small(epochs=2).fit(X, y, X, y).export_arrays()
    for key in (
        "mean",
        "std",
        "conv1_weight",
        "conv3_bias",
        "head_weight",
        "head_bias",
    ):
        assert key in arrays
    assert arrays["conv1_weight"].shape == (8, CHANNELS, 5)
