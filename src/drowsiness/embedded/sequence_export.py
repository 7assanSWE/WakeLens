"""Numpy runtime and INT8 post-training quantization for the temporal CNN.

The device never needs PyTorch: the trained network's weights are exported to
an ``.npz`` and evaluated with numpy. With ``dtype="int8"``, each conv/linear
weight tensor is quantized per output channel (symmetric, scale =
max|w| / 127) and dequantized at load time; biases and the input
normalization stay float32. run_train_nn.py measures the effect with the same
quantization check as the classical models.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from drowsiness.models.sequences import (
    SEQUENCE_CHANNELS,
    downsample,
    frame_channels,
    pool_factor,
)

FORMAT_VERSION = 1
LAYERS = ("conv1", "conv2", "conv3", "head")
DTYPES = ("int8", "float32", "float64")


def quantize_int8(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel INT8 quantization: ``(q, scale)``.

    ``weight ~= q * scale[:, None, ...]``; an all-zero channel gets scale 1.
    """
    flat = np.abs(weight.reshape(weight.shape[0], -1)).max(axis=1)
    scale = np.where(flat > 0, flat / 127.0, 1.0).astype(np.float32)
    shape = (-1,) + (1,) * (weight.ndim - 1)
    q = np.clip(np.round(weight / scale.reshape(shape)), -127, 127).astype(np.int8)
    return q, scale


def save_sequence_export(
    arrays: dict[str, np.ndarray],
    path: str | Path,
    *,
    name: str,
    sample_hz: float,
    dtype: str = "int8",
) -> Path:
    """Write a temporal CNN export (arrays from ``TemporalClassifier.export_arrays``).

    Raises:
        ValueError: On an unknown dtype.
    """
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}")
    out: dict[str, np.ndarray] = {
        "mean": arrays["mean"].astype(np.float32),
        "std": arrays["std"].astype(np.float32),
    }
    for layer in LAYERS:
        weight, bias = arrays[f"{layer}_weight"], arrays[f"{layer}_bias"]
        out[f"{layer}_bias"] = bias.astype(
            np.float32 if dtype != "float64" else np.float64
        )
        if dtype == "int8":
            q, scale = quantize_int8(weight)
            out[f"{layer}_weight_q"], out[f"{layer}_scale"] = q, scale
        else:
            out[f"{layer}_weight"] = weight.astype(dtype)
    meta = {
        "format_version": FORMAT_VERSION,
        "name": name,
        "kind": "temporal_cnn",
        "dtype": dtype,
        "channels": list(SEQUENCE_CHANNELS),
        "sample_hz": sample_hz,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, meta=np.array(json.dumps(meta)), **out)
    return path


def _conv1d(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Same-padded 1D convolution: x (B, Cin, T), weight (Cout, Cin, K)."""
    pad = weight.shape[2] // 2
    padded = np.pad(x, ((0, 0), (0, 0), (pad, pad)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, weight.shape[2], axis=2)
    return np.einsum("bctk,ock->bot", windows, weight) + bias[None, :, None]


def _maxpool2(x: np.ndarray) -> np.ndarray:
    steps = x.shape[2] // 2
    return x[:, :, : 2 * steps].reshape(x.shape[0], x.shape[1], steps, 2).max(axis=3)


class ExportedSequenceModel:
    """Numpy inference for an exported temporal CNN."""

    needs_sequence = True

    def __init__(self, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
        """Dequantize weights once (use :meth:`load`)."""
        if (
            meta.get("format_version") != FORMAT_VERSION
            or meta.get("kind") != "temporal_cnn"
        ):
            raise ValueError("Not a temporal CNN export of a supported version")
        if meta["channels"] != list(SEQUENCE_CHANNELS):
            raise ValueError("Exported model expects different sequence channels")
        self.meta, self.name = meta, meta["name"]
        self.mean = arrays["mean"].astype(np.float64)
        self.std = arrays["std"].astype(np.float64)
        self.layers = {}
        for layer in LAYERS:
            if f"{layer}_weight_q" in arrays:
                scale = arrays[f"{layer}_scale"].astype(np.float64)
                q = arrays[f"{layer}_weight_q"].astype(np.float64)
                weight = q * scale.reshape((-1,) + (1,) * (q.ndim - 1))
            else:
                weight = arrays[f"{layer}_weight"].astype(np.float64)
            self.layers[layer] = (weight, arrays[f"{layer}_bias"].astype(np.float64))

    @classmethod
    def load(cls, path: str | Path) -> ExportedSequenceModel:
        """Load an export written by :func:`save_sequence_export`.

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

    def predict_sequences(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        """Drowsiness probability per ``(steps, channels)`` sequence."""
        z = (np.asarray(X, dtype=np.float64) - self.mean) / self.std
        z[..., -1] = X[..., -1]  # the measured flag is not standardized
        x = z.transpose(0, 2, 1)
        x = _maxpool2(np.maximum(_conv1d(x, *self.layers["conv1"]), 0))
        x = _maxpool2(np.maximum(_conv1d(x, *self.layers["conv2"]), 0))
        x = np.maximum(_conv1d(x, *self.layers["conv3"]), 0).mean(axis=2)
        weight, bias = self.layers["head"]
        logits = x @ weight.T + bias
        return 1.0 / (1.0 + np.exp(-logits[:, 0]))

    def predict_frames(self, frames: pd.DataFrame, fps: float) -> float:
        """Score one live window of normalized frames (the pipeline's buffer)."""
        channels = downsample(
            frame_channels(frames), pool_factor(fps, self.meta["sample_hz"])
        )
        return float(self.predict_sequences(channels[None])[0])
