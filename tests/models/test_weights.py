import numpy as np
import pandas as pd
import pytest

from drowsiness.models.classical import logistic_regression
from drowsiness.models.weights import sample_weights

from .windows_factory import make_windows


def test_subject_weighting_gives_every_subject_equal_total():
    windows = pd.DataFrame({"subject_id": ["a"] * 3 + ["b"], "source": "x"})
    w = sample_weights(windows, "subject")
    assert w.mean() == pytest.approx(1.0)
    assert w[:3].sum() == pytest.approx(w[3])
    assert sample_weights(windows, "none") is None


def test_source_subject_weighting_balances_sources():
    windows = pd.DataFrame(
        {"subject_id": ["a", "b", "c", "c"], "source": ["x", "x", "y", "y"]}
    )
    w = sample_weights(windows, "source_subject")
    assert w[:2].sum() == pytest.approx(w[2:].sum())
    with pytest.raises(ValueError, match="source"):
        sample_weights(windows.drop(columns="source"), "source_subject")
    with pytest.raises(ValueError, match="Unknown"):
        sample_weights(windows, "people")


def test_classical_models_accept_sample_weight():
    windows = make_windows(4)
    X, y = windows, windows["label"].astype(int).to_numpy()
    plain = logistic_regression(C=1.0, seed=0).fit(X, y).predict_scores(X)
    weights = np.where(windows["subject_id"] == "s00", 10.0, 1.0)
    weighted = (
        logistic_regression(C=1.0, seed=0)
        .fit(X, y, sample_weight=weights)
        .predict_scores(X)
    )
    assert not np.allclose(plain, weighted)
    with pytest.raises(ValueError, match="sample_weight shape"):
        logistic_regression(C=1.0, seed=0).fit(X, y, sample_weight=weights[:3])
