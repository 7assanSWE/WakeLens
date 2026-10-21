"""Index the UTA-RLDD video release for the pipeline.

Scans ``datasets.uta_rldd.videos_dir`` (the folder holding ``Fold1_part1``,
...) and writes, under ``datasets.uta_rldd.root``: ``sequences.csv``,
``labels.csv`` (0 -> alert, 10 -> drowsy; low-vigilance videos unlabeled),
``sessions.csv`` (``vigilance``, ``lighting``, ``fold``), ``calibration.csv``
(every session -> the subject's alert video), ``folds.json`` (the official
folds) and ``manifest.json`` (provenance). Frame rates come from each
video's container.

Usage:
    python scripts/prepare_uta_rldd.py [--subjects 01 02 ...] [--checksums]
        [--config PATH] [--overwrite]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from drowsiness.config import load_config, require, resolve_path
from drowsiness.datasets.index import write_index
from drowsiness.datasets.uta_rldd import (
    calibration_references,
    find_videos,
    official_folds,
)
from drowsiness.landmarks.video import frame_timestamp_ms, probe_video

logger = logging.getLogger("prepare_uta_rldd")
DATASET = "uta_rldd"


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
        FileNotFoundError: If the video folder or its ``Fold*`` folders are
            missing.
        ValueError: On an unreadable video or an unexpected file layout.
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
    fps_override = entry.get("fps")
    videos = find_videos(videos_dir, args.subjects)
    logger.info("Found %d videos under %s", len(videos), videos_dir)

    sequences, labels, sessions = [], [], []
    for video in videos:
        fps, frames = probe_video(video.path)
        effective_fps = float(fps_override) if fps_override else fps
        if not effective_fps > 0 or frames <= 0:
            raise ValueError(
                f"{video.path}: container reports fps={fps}, frames={frames}; "
                f"set datasets.{DATASET}.fps"
            )
        sequences.append(
            {
                "subject_id": video.subject_id,
                "session_id": video.session_id,
                "video": video.path.relative_to(videos_dir).as_posix(),
                "fps": fps,
                "frames": frames,
                "fps_override": fps_override,
            }
        )
        if video.label is not None:
            labels.append(
                {
                    "subject_id": video.subject_id,
                    "session_id": video.session_id,
                    "start_ms": 0,
                    "end_ms": frame_timestamp_ms(frames, effective_fps),
                    "label": video.label,
                }
            )
        sessions.append(
            {
                "subject_id": video.subject_id,
                "session_id": video.session_id,
                "vigilance": video.vigilance,
                # Indoor recordings, mostly in ordinary room light.
                "lighting": "day",
                "fold": video.fold,
                "source": DATASET,
            }
        )
    calibration = [
        {"subject_id": s, "session_id": k, "calibration_session_id": ref}
        for (s, k), ref in calibration_references(videos).items()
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
        folds=official_folds(videos),
        checksums=args.checksums,
        overwrite=args.overwrite,
    )

    subjects = {v.subject_id for v in videos}
    no_alert = sorted(subjects - {s for s, _ in calibration_references(videos)})
    logger.info(
        "Indexed %d sessions from %d subjects (%d labeled) into %s",
        len(videos),
        len(subjects),
        len(labels),
        root,
    )
    if no_alert:
        logger.warning(
            "Subjects without an alert video calibrate on each session's own "
            "first seconds: %s",
            no_alert,
        )
    return root


if __name__ == "__main__":
    main()
