"""Record one labeled session from the camera, following a scripted protocol.

Opens the camera, measures its real frame rate, then walks the subject through
the protocol (on-screen prompts), running the Phase 3 calibration live during
the first segment and re-prompting if it is rejected. Writes
``<raw_dir>/<dataset>/<subject>/<session>.avi`` plus ``.frames.csv`` and
``.session.json`` (conditions, KSS sleepiness ratings, calibration attempts,
segment frames). See data/collection_protocol.md for the procedure.

Usage:
    python scripts/record_session.py --subject S01 --session day_1
        --condition lighting=day [--condition glasses=no ...]
        [--kss-start 3] [--kss-end 4] [--notes TEXT] [--protocol PATH]
        [--camera 0] [--no-preview] [--config PATH]

Keys in the preview window: q = stop (during calibration: abort, nothing
saved); after a rejected calibration: r = retry, q = abort.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from drowsiness.calibration.live import LiveCalibrator
from drowsiness.collection.protocol import load_protocol, schedule
from drowsiness.collection.recorder import (
    FrameSource,
    HeadlessUI,
    RecorderUI,
    probe_fps,
    run_recording,
    session_paths,
)
from drowsiness.config import load_config, require, resolve_path
from drowsiness.landmarks.extractor import LandmarkExtractor

logger = logging.getLogger("record_session")
WINDOW = "Drowsiness data collection"
KSS_HELP = (
    "Karolinska Sleepiness Scale: 1 extremely alert, 3 alert, 5 neither, "
    "7 sleepy but no effort to stay awake, 9 very sleepy, fighting sleep"
)


def clock() -> float:
    """Monotonic seconds (replaceable in tests)."""
    return time.monotonic()


def open_camera(index: int) -> FrameSource:
    """Open a camera with OpenCV.

    Raises:
        RuntimeError: If the camera cannot be opened.
    """
    capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera {index}")
    return capture


class OpenCvUI:
    """Preview window with prompt overlay; the overlay is not recorded."""

    def show(self, frame: np.ndarray, lines: Sequence[str]) -> str | None:
        """Draw status lines on a copy of the frame and show it."""
        view = frame.copy()
        for i, line in enumerate(lines):
            y = 30 + 30 * i
            cv2.putText(
                view, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4
            )
            cv2.putText(
                view, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1
            )
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(1) & 0xFF
        return chr(key) if key != 0xFF else None

    def ask_retry(
        self, reasons: Sequence[str], attempt: int, max_attempts: int
    ) -> bool:
        """Show why calibration failed and wait for r (retry) or q (quit)."""
        screen = np.zeros((240, 800, 3), np.uint8)
        lines = [
            f"Calibration rejected (attempt {attempt}/{max_attempts}):",
            ", ".join(reasons),
            "Face the camera, eyes open, keep still.",
            "Press r to retry, q to quit.",
        ]
        for i, line in enumerate(lines):
            cv2.putText(
                screen,
                line,
                (10, 40 + 45 * i),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                1,
            )
        cv2.imshow(WINDOW, screen)
        while True:
            key = chr(cv2.waitKey(0) & 0xFF)
            if key in ("r", "q"):
                return key == "r"


def parse_conditions(items: Sequence[str]) -> dict[str, str]:
    """``["lighting=day", "glasses=no"]`` -> ``{"lighting": "day", "glasses": "no"}``.

    Raises:
        ValueError: On an item without ``=`` or a repeated key.
    """
    conditions: dict[str, str] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key or not value:
            raise ValueError(f"Condition must look like key=value, got {item!r}")
        if key in conditions:
            raise ValueError(f"Condition {key!r} given twice")
        conditions[key] = value
    return conditions


def ask_kss(when: str, given: int | None) -> int:
    """Return a 1-9 KSS rating, asking on the terminal if not given.

    Raises:
        ValueError: If the rating is outside 1-9.
    """
    if given is None:
        print(KSS_HELP)
        given = int(input(f"KSS rating {when} the session (1-9): "))
    if not 1 <= given <= 9:
        raise ValueError(f"KSS must be 1-9, got {given}")
    return given


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subject", required=True, help="Subject ID, e.g. S01")
    parser.add_argument("--session", required=True, help="Session ID, e.g. day_1")
    parser.add_argument(
        "--condition",
        action="append",
        default=[],
        help="Condition tag key=value (repeatable); lighting is required",
    )
    parser.add_argument("--kss-start", type=int, help="KSS rating before (1-9)")
    parser.add_argument("--kss-end", type=int, help="KSS rating after (1-9)")
    parser.add_argument("--notes", default="", help="Free-text notes")
    parser.add_argument("--protocol", type=Path, help="Protocol YAML")
    parser.add_argument("--camera", type=int, help="Camera index")
    parser.add_argument("--no-preview", action="store_true", help="No window")
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Record one session and return its metadata.

    Raises:
        ValueError: On invalid conditions or KSS ratings, or a missing
            ``evaluation.condition_column`` tag.
        FileExistsError: If the session was already recorded.
        RecordingAborted: If the operator aborts during calibration.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    recording = require(config, "recording")

    conditions = parse_conditions(args.condition)
    required_tag = require(config, "evaluation.condition_column")
    if required_tag not in conditions:
        raise ValueError(f"Pass --condition {required_tag}=... (needed by Phase 8)")
    kss_start = ask_kss("before", args.kss_start)

    protocol_path = resolve_path(args.protocol or recording["protocol"])
    protocol = load_protocol(protocol_path, require(config, "calibration.duration_s"))
    raw_root = resolve_path(require(config, "paths.raw_dir")) / recording["dataset"]
    paths = session_paths(raw_root, args.subject, args.session)
    if paths.existing():
        raise FileExistsError(f"Session already recorded: {paths.existing()}")

    camera_index = recording["camera_index"] if args.camera is None else args.camera
    camera = open_camera(camera_index)
    ui: RecorderUI = HeadlessUI() if args.no_preview else OpenCvUI()
    try:
        ok, first = camera.read()
        if not ok:
            raise RuntimeError(f"Camera {camera_index} returned no frame")
        height, width = first.shape[:2]
        fps = probe_fps(camera, recording["probe_frames"], clock)
        logger.info("Camera %d: %dx%d at %.2f fps", camera_index, width, height, fps)

        meta = run_recording(
            camera,
            paths=paths,
            fps=fps,
            frame_size=(width, height),
            schedule=schedule(protocol, fps),
            make_extractor=lambda: LandmarkExtractor.from_config(config),
            make_calibrator=lambda: LiveCalibrator.from_config(config),
            max_attempts=recording["max_calibration_attempts"],
            ui=ui,
            clock=clock,
            codec=recording["codec"],
            session_info={
                "dataset": recording["dataset"],
                "subject_id": args.subject,
                "session_id": args.session,
                "conditions": conditions,
                "protocol": protocol.name,
                "kss_start": kss_start,
                "notes": args.notes,
                "camera_index": camera_index,
            },
        )
    finally:
        release = getattr(camera, "release", None)
        if release is not None:
            release()
        if not args.no_preview:
            cv2.destroyAllWindows()

    meta["kss_end"] = ask_kss("after", args.kss_end)
    paths.meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    verdict = "accepted" if meta["calibration"]["is_acceptable"] else "REJECTED"
    logger.info(
        "Saved %s: %d frames at %.2f fps, calibration %s after %d attempt(s)%s",
        paths.video,
        meta["frames"],
        meta["fps"],
        verdict,
        len(meta["calibration_attempts"]),
        ", stopped early" if meta["stopped_early"] else "",
    )
    logger.info(
        "Next: python scripts/label_session.py from-protocol %s", paths.meta_json
    )
    return meta


if __name__ == "__main__":
    main()
