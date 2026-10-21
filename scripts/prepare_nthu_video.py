"""Index the original NTHU-DDD video release for the pipeline.

Scans ``datasets.nthu_video.videos_dir`` for
``<subject>/<scenario>/<behavior>`` videos and their per-frame
``*_drowsiness.txt`` labels, and writes, under ``datasets.nthu_video.root``:
``sequences.csv``, ``labels.csv``, ``sessions.csv`` (``lighting``,
``glasses``, ``partition``), ``calibration.csv`` (the same subject and
scenario's ``nonsleepyCombination`` recording) and ``manifest.json``.

Timestamps use each video's own frame rate (30 fps day, 15 fps night in the
original release) unless ``datasets.nthu_video.fps_by_lighting`` overrides
it. A label file whose length differs from the video's frame count by more
than ``label_tolerance_frames`` aborts the run. Videos without a label file
are indexed (they can serve as calibration references) but stay unlabeled.

Usage:
    python scripts/prepare_nthu_video.py [--subjects 001 002 ...] [--checksums]
        [--config PATH] [--overwrite]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from drowsiness.config import load_config, require, resolve_path
from drowsiness.datasets.index import write_index
from drowsiness.datasets.nthu_ddd import label_intervals
from drowsiness.datasets.nthu_video import (
    align_labels,
    calibration_references,
    find_recordings,
    read_frame_labels,
)
from drowsiness.landmarks.video import probe_video

logger = logging.getLogger("prepare_nthu_video")
DATASET = "nthu_video"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--subjects", nargs="+", help="Only these subject folders (pilot run)"
    )
    parser.add_argument(
        "--checksums", action="store_true", help="Record each video's SHA-256"
    )
    parser.add_argument("--config", type=Path, help="Config YAML")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing index"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Build the index and return its directory.

    Raises:
        FileNotFoundError: If the video folder is missing or holds no videos.
        ValueError: On misaligned labels or an unreadable video.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    entry = require(config, f"datasets.{DATASET}")
    videos_dir = resolve_path(entry["videos_dir"])
    if not videos_dir.is_dir():
        raise FileNotFoundError(
            f"Video folder {videos_dir} not found; set datasets.{DATASET}.videos_dir"
        )
    fps_by_lighting = entry.get("fps_by_lighting") or {}
    tolerance = int(entry["label_tolerance_frames"])
    recordings = find_recordings(videos_dir, args.subjects)
    logger.info("Found %d videos under %s", len(recordings), videos_dir)

    sequences, labels, sessions = [], [], []
    for rec in recordings:
        fps, frames = probe_video(rec.video)
        override = fps_by_lighting.get(rec.lighting)
        effective_fps = float(override) if override else fps
        if not effective_fps > 0:
            raise ValueError(
                f"{rec.video}: container reports no frame rate; "
                f"set datasets.{DATASET}.fps_by_lighting.{rec.lighting}"
            )
        sequences.append(
            {
                "subject_id": rec.subject_id,
                "session_id": rec.session_id,
                "video": rec.video.relative_to(videos_dir).as_posix(),
                "fps": fps,
                "frames": frames,
                "fps_override": override,
            }
        )
        if rec.label_file is None:
            logger.warning("%s: no label file; left unlabeled", rec.video)
        else:
            try:
                frame_labels = align_labels(
                    read_frame_labels(rec.label_file), frames, tolerance
                )
            except ValueError as err:
                raise ValueError(f"{rec.subject_id}/{rec.session_id}: {err}") from err
            labels += [
                {
                    "subject_id": rec.subject_id,
                    "session_id": rec.session_id,
                    "start_ms": start,
                    "end_ms": end,
                    "label": label,
                }
                for start, end, label in label_intervals(frame_labels, effective_fps)
            ]
        sessions.append(
            {
                "subject_id": rec.subject_id,
                "session_id": rec.session_id,
                "lighting": rec.lighting,
                "glasses": rec.glasses,
                "partition": rec.partition,
                "source": DATASET,
            }
        )
    calibration = [
        {"subject_id": s, "session_id": k, "calibration_session_id": ref}
        for (s, k), ref in calibration_references(recordings).items()
    ]
    root = write_index(
        entry,
        dataset=DATASET,
        sequences=pd.DataFrame(sequences),
        labels=pd.DataFrame(
            labels, columns=["subject_id", "session_id", "start_ms", "end_ms", "label"]
        ),
        sessions=pd.DataFrame(sessions),
        calibration=pd.DataFrame(
            calibration, columns=["subject_id", "session_id", "calibration_session_id"]
        ),
        checksums=args.checksums,
        overwrite=args.overwrite,
    )
    table = pd.DataFrame(sessions)
    logger.info(
        "Indexed %d sessions from %d subjects into %s (%s)",
        len(recordings),
        table["subject_id"].nunique(),
        root,
        ", ".join(
            f"{k}: {v} sessions"
            for k, v in table.groupby(["partition", "lighting"]).size().items()
        ),
    )
    return root


if __name__ == "__main__":
    main()
