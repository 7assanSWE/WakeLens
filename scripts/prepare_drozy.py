"""Index the DROZY archive (near-infrared, lights-off tests) for the pipeline.

Reads ``datasets.drozy.archive`` (``DROZY.zip`` as downloaded from ORBi) and
writes, under ``datasets.drozy.root``:

- ``videos/<subject>-<test>.mp4``: the test videos, extracted;
- ``KSS.txt``, ``README.md`` and the license agreement, for reference;
- ``sequences.csv``: one row per session (subject, session, video, fps and
  frame count from the container, KSS, label);
- ``labels.csv``: one interval per session covering the whole video, drowsy
  when KSS >= ``datasets.drozy.kss_drowsy_at_least``, else alert;
- ``sessions.csv``: condition tags (``lighting``: day = test 1 with the room
  lights on, night = tests 2-3 with the lights off; ``kss``);
- ``calibration.csv``: every session calibrates on the subject's test 1
  (rested, all alert); subjects without one calibrate on their own start.

Usage:
    python scripts/prepare_drozy.py [--config PATH] [--overwrite]
"""

from __future__ import annotations

import argparse
import logging
import shutil
import zipfile
from pathlib import Path

import cv2
import pandas as pd

from drowsiness.config import load_config, require, resolve_path
from drowsiness.datasets.drozy import calibration_references, find_sessions, parse_kss
from drowsiness.landmarks.video import frame_timestamp_ms

logger = logging.getLogger("prepare_drozy")

DOCS = {
    "DROZY/KSS.txt": "KSS.txt",
    "DROZY/README.md": "README.md",
    "DROZY/DROZY-LicenseAgreement-20180718.pdf": "DROZY-LicenseAgreement.pdf",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, help="Config YAML")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing index"
    )
    return parser.parse_args(argv)


def probe_video(path: Path) -> tuple[float, int]:
    """Container frame rate and frame count.

    Raises:
        ValueError: If OpenCV cannot open the video or it reports no frame rate.
    """
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"OpenCV could not open video: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        capture.release()
    if not fps > 0:
        raise ValueError(f"{path} reports no frame rate")
    return fps, frames


def main(argv: list[str] | None = None) -> Path:
    """Build the index and return its directory.

    Raises:
        FileNotFoundError: If the archive does not exist.
        FileExistsError: If an index exists and ``--overwrite`` was not given.
        ValueError: If the archive holds no test video.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    entry = require(config, "datasets.drozy")
    archive = resolve_path(entry["archive"])
    root = resolve_path(entry["root"])
    videos_dir = resolve_path(entry["videos_dir"])
    threshold = int(entry["kss_drowsy_at_least"])
    if not archive.is_file():
        raise FileNotFoundError(
            f"{archive} not found; download DROZY.zip from "
            "https://orbi.uliege.be/handle/2268/191620"
        )
    if (root / "sequences.csv").exists():
        if not args.overwrite:
            raise FileExistsError(f"An index exists under {root}; pass --overwrite")
        shutil.rmtree(root)

    with zipfile.ZipFile(archive) as zf:
        members = zf.namelist()
        kss = parse_kss(zf.read("DROZY/KSS.txt").decode("ascii"))
        sessions, problems = find_sessions(members, kss)
        if not sessions:
            raise ValueError(f"No test videos found in {archive}")
        videos_dir.mkdir(parents=True, exist_ok=True)
        for member, name in DOCS.items():
            if member in members:
                (root / name).write_bytes(zf.read(member))
        rows = []
        for session in sessions:
            # Output names are built here, never taken from the archive.
            video = videos_dir / f"{session.subject_id}-{session.test}.mp4"
            with zf.open(session.member) as src, video.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            fps, frames = probe_video(video)
            rows.append(
                {
                    "subject_id": session.subject_id,
                    "session_id": session.session_id,
                    "video": video.name,
                    "fps": fps,
                    "frames": frames,
                    "lighting": session.lighting,
                    "kss": session.kss,
                    "label": session.label(threshold),
                }
            )

    manifest = pd.DataFrame(rows)
    manifest.to_csv(root / "sequences.csv", index=False)
    pd.DataFrame(
        {
            "subject_id": manifest["subject_id"],
            "session_id": manifest["session_id"],
            "start_ms": 0,
            "end_ms": [
                frame_timestamp_ms(n, fps)
                for n, fps in zip(manifest["frames"], manifest["fps"], strict=True)
            ],
            "label": manifest["label"],
        }
    ).to_csv(resolve_path(entry["labels_path"]), index=False)
    manifest[["subject_id", "session_id", "lighting", "kss"]].to_csv(
        resolve_path(entry["sessions_path"]), index=False
    )
    references = calibration_references(sessions)
    pd.DataFrame(
        [
            {"subject_id": s, "session_id": k, "calibration_session_id": ref}
            for (s, k), ref in references.items()
        ],
        columns=["subject_id", "session_id", "calibration_session_id"],
    ).to_csv(resolve_path(entry["calibration_path"]), index=False)

    for problem in problems:
        logger.warning(problem)
    for lighting, part in manifest.groupby("lighting"):
        logger.info(
            "%-5s: %2d subjects, %2d sessions (%d drowsy), fps %s",
            lighting,
            part["subject_id"].nunique(),
            len(part),
            int(part["label"].sum()),
            sorted(part["fps"].unique()),
        )
    uncalibrated = len(manifest) - len(references)
    if uncalibrated:
        logger.warning(
            "%d sessions have no test-1 reference and will calibrate on their "
            "own first seconds",
            uncalibrated,
        )
    logger.info("Indexed %d sessions into %s", len(manifest), root)
    return root


if __name__ == "__main__":
    main()
