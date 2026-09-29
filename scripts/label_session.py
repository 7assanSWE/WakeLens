"""Label a recorded session into the dataset's labels.csv and sessions.csv.

Two modes, both reading the ``<session>.session.json`` written by
record_session.py:

- ``from-protocol``: labels come from the recorded protocol segments
  (exact frame boundaries; acted drowsiness).
- ``manual``: review the video and mark labels by hand (keys: 0 alert from
  here, 1 drowsy from here, u unlabeled from here, space play/pause, a/d one
  frame, j/l five seconds, s save, q quit without saving).

Either way the session's rows in ``labels.csv`` and its condition tags in
``sessions.csv`` (paths from ``datasets.<dataset>``) are replaced, never
duplicated.

Usage:
    python scripts/label_session.py from-protocol SESSION.session.json
    python scripts/label_session.py manual SESSION.session.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import cv2

from drowsiness.collection.labeling import (
    ManualLabeler,
    label_table_rows,
    upsert_session_rows,
)
from drowsiness.collection.protocol import label_rows
from drowsiness.config import load_config, require, resolve_path

logger = logging.getLogger("label_session")
WINDOW = "Label session"
LABEL_NAMES = {0: "ALERT", 1: "DROWSY", None: "unlabeled"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("from-protocol", "manual"))
    parser.add_argument("session_json", type=Path, help="<session>.session.json")
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def review(video: Path, n_frames: int, fps: float) -> list[tuple[int, int, int]] | None:
    """Open the review window; return intervals on save, None on quit."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {video}")
    labeler = ManualLabeler(n_frames, fps)
    shown = -1
    frame = None
    try:
        while True:
            if labeler.position != shown:
                if labeler.position != shown + 1:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, labeler.position)
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Could not read frame {labeler.position}")
                shown = labeler.position
            view = frame.copy()
            label = LABEL_NAMES[labeler.label_at(labeler.position)]
            text = f"frame {shown}/{n_frames - 1}  {shown / fps:6.1f} s  {label}"
            cv2.putText(
                view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4
            )
            cv2.putText(
                view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1
            )
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(max(1, round(1000 / fps)) if labeler.playing else 50)
            action = labeler.handle(chr(key & 0xFF) if key != -1 else None)
            if action == "save":
                return labeler.intervals()
            if action == "quit":
                return None
            labeler.tick()
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> Path | None:
    """Label one session; return the labels.csv path (None if not saved).

    Raises:
        FileNotFoundError: If the session metadata is missing.
        ValueError: If the dataset has no labels/sessions paths configured.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    if not args.session_json.is_file():
        raise FileNotFoundError(f"Session metadata not found: {args.session_json}")
    meta: dict[str, Any] = json.loads(args.session_json.read_text(encoding="utf-8"))
    subject, session = meta["subject_id"], meta["session_id"]
    dataset = require(config, f"datasets.{meta['dataset']}")
    labels_path = resolve_path(dataset["labels_path"])
    sessions_path = resolve_path(dataset["sessions_path"])

    if not meta["calibration"]["is_acceptable"]:
        logger.warning(
            "%s/%s: calibration was REJECTED (%s); the offline pipeline will skip it",
            subject,
            session,
            ", ".join(meta["calibration"]["rejection_reasons"]),
        )
    if meta["stopped_early"]:
        logger.warning("%s/%s: recording stopped early", subject, session)

    if args.mode == "from-protocol":
        rows = label_rows(subject, session, meta["segments"], meta["fps"])
    else:
        video = args.session_json.with_name(meta["video"])
        intervals = review(video, meta["frames"], meta["fps"])
        if intervals is None:
            logger.info("Quit without saving")
            return None
        rows = label_table_rows(subject, session, intervals)
    if not rows:
        raise ValueError(f"{subject}/{session}: no labeled frames to write")

    replaced = upsert_session_rows(labels_path, rows, sort_by=["start_ms"])
    upsert_session_rows(
        sessions_path,
        [{"subject_id": subject, "session_id": session, **meta["conditions"]}],
    )
    drowsy_s = sum((r["end_ms"] - r["start_ms"]) for r in rows if r["label"] == 1)
    logger.info(
        "%s/%s: wrote %d label intervals (%.0f s drowsy)%s to %s",
        subject,
        session,
        len(rows),
        drowsy_s / 1000,
        f", replacing {replaced}" if replaced else "",
        labels_path,
    )
    return labels_path


if __name__ == "__main__":
    main()
