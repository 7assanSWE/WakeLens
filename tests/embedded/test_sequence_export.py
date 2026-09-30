import numpy as np
import pandas as pd
import pytest

from drowsiness.embedded.sequence_export import (
    ExportedSequenceModel,
    quantize_int8,
    save_sequence_export,
)

torch = pytest.importorskip("torch")

from drowsiness.models.temporal_nn import TemporalClassifier  # noqa: E402

STEPS, CHANNELS = 40, 6


def sequences(n, seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype(int)
    x = rng.normal(0, 0.05, size=(n, STEPS, CHANNELS)).astype(np.float32)
    x[:, :, 0] += 1.0
    x[:, :, -1] = 1.0
    x[rng.random((n, STEPS)) < 0.05, :] = 0.0  # some unmeasured frames
    for i in np.flatnonzero(y):
        start = rng.integers(0, STEPS - 10)
        x[i, start : start + 10, 0] = 0.2
    return x, y


@pytest.fixture(scope="module")
def trained():
    X, y = sequences(160, seed=1)
    Xv, yv = sequences(60, seed=2)
    model = TemporalClassifier(width=8, epochs=20, patience=10, seed=0).fit(
        X, y, Xv, yv
    )
    return model, Xv


def test_quantize_int8_hand_checked():
    # scale = max|w| / 127 per row; 0.5 / (1/127) = 63.5 rounds to 64 (half to
    # even); 0.1 / (0.254/127) = 50.0.
    w = np.array([[0.5, -1.0], [0.0, 0.0], [0.254, 0.1]])
    q, scale = quantize_int8(w)
    np.testing.assert_allclose(scale, [1 / 127, 1.0, 0.254 / 127], rtol=1e-6)
    np.testing.assert_array_equal(q, [[64, -127], [0, 0], [127, 50]])


def test_float64_export_matches_pytorch_exactly(tmp_path, trained):
    model, X = trained
    path = save_sequence_export(
        model.export_arrays(),
        tmp_path / "m.npz",
        name="t",
        sample_hz=10,
        dtype="float64",
    )
    exported = ExportedSequenceModel.load(path)
    np.testing.assert_allclose(
        exported.predict_sequences(X), model.predict_sequences(X), atol=1e-6
    )


def test_int8_export_stays_close(tmp_path, trained):
    model, X = trained
    path = save_sequence_export(
        model.export_arrays(), tmp_path / "q.npz", name="t", sample_hz=10
    )
    exported = ExportedSequenceModel.load(path)
    original = model.predict_sequences(X)
    quantized = exported.predict_sequences(X)
    assert np.max(np.abs(quantized - original)) < 0.05
    assert np.mean((quantized >= 0.5) == (original >= 0.5)) >= 0.95
    with np.load(path) as data:
        assert data["conv1_weight_q"].dtype == np.int8


def test_predict_frames_pools_like_training(tmp_path, trained):
    model, _ = trained
    exported = ExportedSequenceModel.load(
        save_sequence_export(
            model.export_arrays(), tmp_path / "m.npz", name="t", sample_hz=10
        )
    )
    # 30 fps, 120 frames -> pooled by 3 -> 40 steps, as in training
    frames = pd.DataFrame(
        {"ear_norm": 1.0, "mar_delta": 0.0, "yaw": 0.0, "pitch": 0.0, "roll": 0.0},
        index=range(120),
    )
    score = exported.predict_frames(frames, fps=30)
    assert 0.0 <= score <= 1.0


def test_bad_exports_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        ExportedSequenceModel.load(tmp_path / "missing.npz")
    with pytest.raises(ValueError, match="dtype"):
        save_sequence_export(
            {}, tmp_path / "x.npz", name="t", sample_hz=10, dtype="int4"
        )
