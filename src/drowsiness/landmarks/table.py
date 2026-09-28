"""Flat per-frame landmark tables: conversion to/from FrameLandmarks and Parquet I/O.

One row per frame with a detected face. Columns:

- ``frame_index``, ``timestamp_ms``, ``image_width``, ``image_height``
- ``detection_confidence`` (NaN when the model reports no score)
- ``lm{i}_x``, ``lm{i}_y``, ``lm{i}_z`` for every ``i`` in ``LANDMARK_SUBSET``
- ``pose_m{r}{c}`` for the 4x4 facial transformation matrix
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from drowsiness.config import require, resolve_path
from drowsiness.landmarks.extractor import FrameLandmarks
from drowsiness.landmarks.indices import LANDMARK_SUBSET

META_COLUMNS: tuple[str, ...] = (
    "frame_index",
    "timestamp_ms",
    "image_width",
    "image_height",
    "detection_confidence",
)
LANDMARK_COLUMNS: tuple[str, ...] = tuple(
    f"lm{i}_{axis}" for i in LANDMARK_SUBSET for axis in ("x", "y", "z")
)
POSE_COLUMNS: tuple[str, ...] = tuple(
    f"pose_m{r}{c}" for r in range(4) for c in range(4)
)
COLUMNS: tuple[str, ...] = META_COLUMNS + LANDMARK_COLUMNS + POSE_COLUMNS

_INT_COLUMNS = ("frame_index", "timestamp_ms", "image_width", "image_height")


def frames_to_table(frames: Iterable[FrameLandmarks]) -> pd.DataFrame:
    """Flatten frames into a table with the columns described in the module doc.

    An empty input yields an empty table that still has every column, so a
    video with no detections is written as a valid (zero-row) table.
    """
    rows = []
    for frame in frames:
        confidence = (
            np.nan if frame.detection_confidence is None else frame.detection_confidence
        )
        rows.append(
            [
                frame.frame_index,
                frame.timestamp_ms,
                frame.image_width,
                frame.image_height,
                confidence,
                *frame.points.reshape(-1),
                *frame.transform.reshape(-1),
            ]
        )
    table = pd.DataFrame(rows, columns=list(COLUMNS))
    table = table.astype({c: "float64" for c in COLUMNS if c not in _INT_COLUMNS})
    return table.astype({c: "int64" for c in _INT_COLUMNS})


def table_to_frames(table: pd.DataFrame) -> list[FrameLandmarks]:
    """Rebuild :class:`FrameLandmarks` objects from a landmark table.

    Raises:
        ValueError: If any expected column is missing.
    """
    missing = [c for c in COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"Landmark table is missing columns: {missing[:5]}...")

    points = table[list(LANDMARK_COLUMNS)].to_numpy(dtype=np.float64)
    poses = table[list(POSE_COLUMNS)].to_numpy(dtype=np.float64)
    frames = []
    for row, (_, meta) in enumerate(table[list(META_COLUMNS)].iterrows()):
        confidence = meta["detection_confidence"]
        frames.append(
            FrameLandmarks(
                frame_index=int(meta["frame_index"]),
                timestamp_ms=int(meta["timestamp_ms"]),
                image_width=int(meta["image_width"]),
                image_height=int(meta["image_height"]),
                points=points[row].reshape(len(LANDMARK_SUBSET), 3),
                transform=poses[row].reshape(4, 4),
                detection_confidence=None if np.isnan(confidence) else confidence,
            )
        )
    return frames


def landmark_table_path(
    config: dict[str, Any], dataset: str, subject: str, session: str
) -> Path:
    """Where a session's landmark table lives.

    Returns:
        ``<paths.processed_dir>/<dataset>/<subject>/<session>.parquet``.

    Raises:
        ValueError: If any name component is empty or contains a path separator.
    """
    for name, value in (
        ("dataset", dataset),
        ("subject", subject),
        ("session", session),
    ):
        if not value or "/" in value or "\\" in value or value in (".", ".."):
            raise ValueError(f"Invalid {name} name: {value!r}")
    processed = resolve_path(require(config, "paths.processed_dir"))
    return processed / dataset / subject / f"{session}.parquet"


def write_landmark_table(table: pd.DataFrame, path: str | Path) -> Path:
    """Write a landmark table to Parquet, creating parent directories.

    Returns:
        The path written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return path


def read_landmark_table(path: str | Path) -> pd.DataFrame:
    """Read a landmark table from Parquet and check its columns.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If any expected column is missing.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Landmark table not found: {path}")
    table = pd.read_parquet(path)
    missing = [c for c in COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing[:5]}...")
    return table
