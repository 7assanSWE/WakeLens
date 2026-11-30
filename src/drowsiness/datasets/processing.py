"""Per-session Phase 1-2 processing shared by the CLI scripts.

One place defines the on-disk outputs of a session:

- ``<session>.parquet`` + ``<session>.meta.json`` (landmarks, extraction stats)
- ``<session>.features.parquet`` + ``<session>.features.meta.json``

:func:`process_sequence` (image-sequence session) and :func:`process_video`
(video session) run both steps and are importable by worker processes for
parallel dataset processing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from drowsiness.config import require
from drowsiness.features.stream import GapReport, compute_frame_features
from drowsiness.landmarks.extractor import LandmarkExtractor
from drowsiness.landmarks.table import read_landmark_table, write_landmark_table
from drowsiness.landmarks.video import (
    ExtractionStats,
    extract_image_sequence,
    extract_video,
)


def save_landmarks(
    table: pd.DataFrame,
    stats: ExtractionStats,
    out_path: Path,
    *,
    dataset: str,
    subject: str,
    session: str,
    model_sha256: str,
) -> Path:
    """Write a landmark table and its ``.meta.json`` sidecar; return the table path."""
    write_landmark_table(table, out_path)
    meta = {
        "dataset": dataset,
        "subject": subject,
        "session": session,
        "model_sha256": model_sha256,
        **stats.to_dict(),
    }
    out_path.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return out_path


def features_path(landmark_path: Path) -> Path:
    """``<session>.features.parquet`` next to ``<session>.parquet``."""
    return landmark_path.with_suffix(".features.parquet")


def compute_and_save_features(
    landmark_path: Path, config: dict[str, Any]
) -> tuple[Path, GapReport]:
    """Compute a session's per-frame features and write them with their meta.

    Raises:
        FileNotFoundError: If the landmark table's ``.meta.json`` is missing.
    """
    meta_path = landmark_path.with_suffix(".meta.json")
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Missing {meta_path}; it is written by run_extract.py (or "
            "extract_dataset.py) and holds the decoded frame count and fps"
        )
    landmark_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    closed_threshold = require(config, "features.ear_closed_threshold")
    report = compute_frame_features(
        read_landmark_table(landmark_path),
        decoded_frames=landmark_meta["decoded_frames"],
        fps=landmark_meta["fps"],
        max_gap_frames=require(config, "features.max_gap_frames"),
        closed_threshold=closed_threshold,
    )
    out_path = features_path(landmark_path)
    report.stream.to_parquet(out_path, index=False)
    meta = {
        "source": landmark_path.name,
        "frames": len(report.stream),
        "ear_closed_threshold": closed_threshold,
        **report.summary(),
    }
    landmark_path.with_suffix(".features.meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return out_path, report


@dataclass(frozen=True)
class SequenceJob:
    """Everything a worker needs to process one session.

    A session is either an ordered list of frame images (``frame_paths``) or
    one video file (``video_path``, with ``frame_paths`` empty).
    """

    dataset: str
    subject_id: str
    session_id: str
    frame_paths: tuple[str, ...]
    fps: float
    out_path: Path
    config: dict[str, Any]


@dataclass(frozen=True)
class VideoJob:
    """Everything a worker needs to process one video session.

    ``fps`` overrides the container's frame rate when set; ``max_frames``
    stops early (pilot runs).
    """

    dataset: str
    subject_id: str
    session_id: str
    video_path: str
    fps: float | None
    out_path: Path
    config: dict[str, Any]
    max_frames: int | None = None


def process_sequence(job: SequenceJob) -> dict[str, Any]:
    """Extract landmarks and features for one session; return a summary row."""
    with LandmarkExtractor.from_config(job.config) as extractor:
        table, stats = extract_image_sequence(
            job.frame_paths,
            extractor,
            fps=job.fps,
            source=f"{job.subject_id}/{job.session_id}",
            warn_failure_rate=require(job.config, "landmarks.warn_failure_rate"),
        )
    return _save_session(job, table, stats)


def process_video(job: VideoJob) -> dict[str, Any]:
    """Extract landmarks and features for one video; return a summary row."""
    with LandmarkExtractor.from_config(job.config) as extractor:
        table, stats = extract_video(
            job.video_path,
            extractor,
            fps=job.fps,
            warn_failure_rate=require(job.config, "landmarks.warn_failure_rate"),
            max_frames=job.max_frames,
        )
    return _save_session(job, table, stats)


def process_job(job: SequenceJob | VideoJob) -> dict[str, Any]:
    """Process one session of either kind (picklable for worker processes)."""
    return process_video(job) if isinstance(job, VideoJob) else process_sequence(job)


def _save_session(
    job: SequenceJob | VideoJob, table: pd.DataFrame, stats: ExtractionStats
) -> dict[str, Any]:
    save_landmarks(
        table,
        stats,
        job.out_path,
        dataset=job.dataset,
        subject=job.subject_id,
        session=job.session_id,
        model_sha256=require(job.config, "landmarks.model_sha256"),
    )
    _, report = compute_and_save_features(job.out_path, job.config)
    return {
        "subject_id": job.subject_id,
        "session_id": job.session_id,
        "frames": stats.decoded_frames,
        "fps": stats.fps,
        "failure_rate": stats.failure_rate,
        "longest_gap_frames": report.longest_gap_frames,
        "low_confidence": report.low_confidence,
    }
