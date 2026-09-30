"""Per-window raw feature sequences for the temporal neural network (Phase 7).

The classical rungs see a window's summary statistics; the temporal model
sees the window's frames themselves, as channels:

- ``ear_norm``, ``mar_delta``, ``yaw``, ``pitch``, ``roll`` (NaN -> 0), and
- ``measured``: 1 where a measurement exists, 0 where the face was missing,
  so the model can tell "no face" from a real zero.

Frames are average-pooled to about ``sample_hz`` to keep the model small.
:func:`frame_channels` is shared by offline training and the live pipeline,
so both feed the model identically.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from drowsiness.calibration.baseline import CalibrationResult, normalize_stream

SEQUENCE_CHANNELS: tuple[str, ...] = (
    "ear_norm",
    "mar_delta",
    "yaw",
    "pitch",
    "roll",
    "measured",
)


def frame_channels(frames: pd.DataFrame) -> np.ndarray:
    """``(n_frames, len(SEQUENCE_CHANNELS))`` float32 array from normalized frames.

    Args:
        frames: Rows with ``ear_norm``, ``mar_delta``, ``yaw``, ``pitch`` and
            ``roll`` (NaN where not measured).
    """
    values = frames[list(SEQUENCE_CHANNELS[:-1])].to_numpy(dtype=np.float64)
    measured = ~np.isnan(frames["ear_norm"].to_numpy(dtype=np.float64))
    values = np.nan_to_num(values, nan=0.0)
    return np.column_stack([values, measured.astype(np.float64)]).astype(np.float32)


def pool_factor(fps: float, sample_hz: float) -> int:
    """Frames averaged per step to reach roughly ``sample_hz`` (at least 1)."""
    return max(1, round(fps / sample_hz))


def downsample(channels: np.ndarray, factor: int) -> np.ndarray:
    """Average consecutive groups of ``factor`` frames (a partial tail is dropped).

    Raises:
        ValueError: If there are fewer frames than ``factor``.
    """
    steps = len(channels) // factor
    if steps == 0:
        raise ValueError(f"{len(channels)} frames cannot be pooled by {factor}")
    trimmed = channels[: steps * factor]
    return trimmed.reshape(steps, factor, channels.shape[1]).mean(axis=1)


def calibration_from_dict(values: Mapping[str, Any]) -> CalibrationResult:
    """Rebuild a CalibrationResult from its ``to_dict()`` form."""
    return CalibrationResult(
        ear_baseline=values["ear_baseline"],
        mar_baseline=values["mar_baseline"],
        ear_iqr=values["ear_iqr"],
        ear_rel_iqr=values.get("ear_rel_iqr"),
        valid_frames=values["valid_frames"],
        total_frames=values["total_frames"],
        rejection_reasons=tuple(values["rejection_reasons"]),
    )


def load_session_channels(
    dataset_dir: Path, windows: pd.DataFrame
) -> dict[tuple[str, str], tuple[np.ndarray, float]]:
    """Normalized channel arrays and fps for every session in ``windows``.

    Uses each session's calibration as recorded by run_windows.py in
    ``windows.meta.json``, so sequences are normalized exactly like the
    summary statistics were.

    Raises:
        FileNotFoundError: If the meta report or a feature table is missing.
        KeyError: If a session has no recorded calibration.
    """
    meta_path = dataset_dir / "windows.meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} not found; run run_windows.py")
    sessions = json.loads(meta_path.read_text(encoding="utf-8"))["sessions"]
    result = {}
    for subject, session in (
        windows[["subject_id", "session_id"]].drop_duplicates().itertuples(index=False)
    ):
        key = f"{subject}/{session}"
        calibration = calibration_from_dict(sessions[key]["calibration"])
        folder = dataset_dir / str(subject)
        stream = pd.read_parquet(folder / f"{session}.features.parquet")
        fps = json.loads((folder / f"{session}.meta.json").read_text(encoding="utf-8"))[
            "fps"
        ]
        result[(str(subject), str(session))] = (
            frame_channels(normalize_stream(stream, calibration)),
            float(fps),
        )
    return result


def window_sequences(
    windows: pd.DataFrame,
    session_channels: Mapping[tuple[str, str], tuple[np.ndarray, float]],
    sample_hz: float,
) -> np.ndarray:
    """``(n_windows, steps, channels)`` sequences in ``windows`` row order.

    Raises:
        ValueError: If windows yield different sequence lengths (sessions
            with different fps pooled to different step counts).
    """
    sequences = []
    for row in windows.itertuples(index=False):
        channels, fps = session_channels[(str(row.subject_id), str(row.session_id))]
        window = channels[row.start_frame : row.stop_frame]
        sequences.append(downsample(window, pool_factor(fps, sample_hz)))
    lengths = {len(s) for s in sequences}
    if len(lengths) > 1:
        raise ValueError(f"Windows pool to different lengths {sorted(lengths)}")
    return (
        np.stack(sequences) if sequences else np.zeros((0, 0, len(SEQUENCE_CHANNELS)))
    )
