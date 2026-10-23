"""Switching between a day model and a night model by image brightness.

The switch looks only at the camera image: a window whose mean frame
brightness is below a cut runs the night model, otherwise the day model. The
cut is fitted on training windows only, halfway across the gap between the
brightest night-source window and the darkest day-source window.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def frame_brightness(frame: np.ndarray) -> float:
    """Mean gray level (0-255) of a BGR frame."""
    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())


def video_brightness(path: str | Path, step: int) -> tuple[pd.DataFrame, int]:
    """Brightness of every ``step``-th frame of a video, and its frame count.

    Returns:
        ``frame`` / ``gray`` samples and the number of frames decoded.

    Raises:
        FileNotFoundError: If the video does not exist.
        ValueError: If it cannot be opened or yields no frame.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    capture = cv2.VideoCapture(str(path))
    rows, index = [], 0
    try:
        if not capture.isOpened():
            raise ValueError(f"OpenCV could not open video: {path}")
        while capture.grab():
            if index % step == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"Could not decode frame {index} of {path}")
                rows.append({"frame": index, "gray": frame_brightness(frame)})
            index += 1
    finally:
        capture.release()
    if not rows:
        raise ValueError(f"No frames decoded from {path}")
    return pd.DataFrame(rows), index


def images_brightness(paths: Sequence[str | Path], step: int) -> pd.DataFrame:
    """Brightness of every ``step``-th image of a frame sequence.

    Raises:
        ValueError: If the sequence is empty or an image cannot be read.
    """
    rows = []
    for index in range(0, len(paths), step):
        frame = cv2.imread(str(paths[index]))
        if frame is None:
            raise ValueError(f"Could not read image {paths[index]}")
        rows.append({"frame": index, "gray": frame_brightness(frame)})
    if not rows:
        raise ValueError("Empty frame sequence")
    return pd.DataFrame(rows)


def window_brightness(samples: pd.DataFrame, windows: pd.DataFrame) -> pd.Series:
    """Mean brightness of the sampled frames inside each window.

    Args:
        samples: ``subject_id``, ``session_id``, ``frame``, ``gray``.
        windows: ``subject_id``, ``session_id``, ``start_frame``,
            ``stop_frame`` (stop exclusive).

    Returns:
        Brightness per window, aligned with ``windows.index``.

    Raises:
        ValueError: If a window has no sampled frame.
    """
    by_session = {
        key: (part["frame"].to_numpy(), part["gray"].to_numpy())
        for key, part in samples.groupby(["subject_id", "session_id"])
    }
    values = []
    for row in windows.itertuples():
        frames, gray = by_session.get((row.subject_id, row.session_id), ([], []))
        inside = (np.asarray(frames) >= row.start_frame) & (
            np.asarray(frames) < row.stop_frame
        )
        if not inside.any():
            raise ValueError(
                f"No brightness sample in {row.subject_id}/{row.session_id} "
                f"frames {row.start_frame}-{row.stop_frame}"
            )
        values.append(float(np.asarray(gray)[inside].mean()))
    return pd.Series(values, index=windows.index, name="brightness")


def fit_switch_cut(brightness: pd.Series, is_night_source: pd.Series) -> float:
    """Midpoint between the brightest night-source and darkest day-source window.

    Raises:
        ValueError: If either group is empty or the two groups overlap.
    """
    night = brightness[is_night_source.astype(bool)]
    day = brightness[~is_night_source.astype(bool)]
    if night.empty or day.empty:
        raise ValueError("Need training windows from both sources to fit the cut")
    if night.max() >= day.min():
        raise ValueError(
            f"Brightness ranges overlap (night up to {night.max():.1f}, "
            f"day from {day.min():.1f}); a single cut cannot separate them"
        )
    return float((night.max() + day.min()) / 2)


def switch_scores(
    day_scores: np.ndarray,
    night_scores: np.ndarray,
    brightness: np.ndarray,
    cut: float,
) -> np.ndarray:
    """Night model's score below ``cut``, day model's score otherwise."""
    return np.where(np.asarray(brightness) < cut, night_scores, day_scores)
