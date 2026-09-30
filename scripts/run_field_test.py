"""Fresh-subject field test: live detector through a scripted protocol (Phase 12).

Checks that the subject is in none of the saved subject splits (never
trained, validated or tested on), then runs the live detector on the camera
(or a replay) while walking the subject through a protocol
(``recording.protocol`` by default) with on-screen prompts. Every frame is
logged with its protocol ``segment`` and ``truth_label`` next to the device
score and alert level, in ``<reports_dir>/device/<timestamp>/``, tagged
``fresh_subject``; summarize_field_tests.py scores it.

If calibration is rejected and retried, the protocol restarts with it, so
prompts and ground truth stay aligned with what the subject is doing.

Usage:
    python scripts/run_field_test.py --subject S07 --condition lighting=day
        [--session NAME] [--protocol PATH] [--dataset nthu_ddd] [--model NAME]
        [--model-source exported|trained] [--camera 0 | --replay LIST.txt ...]
        [--no-preview] [--no-sound] [--gpio] [--config PATH]
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2

from drowsiness.calibration.live import LiveCalibrator
from drowsiness.collection.labeling import parse_conditions
from drowsiness.collection.protocol import (
    ScheduledSegment,
    Segment,
    load_protocol,
    schedule,
)
from drowsiness.collection.recorder import FrameSource, probe_fps
from drowsiness.config import load_config, require, resolve_path
from drowsiness.datasets.split import split_memberships
from drowsiness.deploy import camera as camera_module
from drowsiness.deploy.alert import AlertController, AlertPolicy
from drowsiness.deploy.camera import ReplayCamera, read_frame_lists
from drowsiness.deploy.model import SOURCES, load_deploy_model
from drowsiness.deploy.outputs import build_outputs
from drowsiness.deploy.pipeline import RealtimePipeline
from drowsiness.deploy.session import (
    SessionLog,
    run_live_session,
    show_frame,
    write_session_logs,
)
from drowsiness.landmarks.extractor import LandmarkExtractor

logger = logging.getLogger("run_field_test")


def clock() -> float:
    """Monotonic seconds (replaceable in tests)."""
    return time.monotonic()


def open_camera(index: int) -> FrameSource:
    """Open the camera (replaceable in tests)."""
    return camera_module.open_camera(index)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subject", required=True, help="Fresh subject ID")
    parser.add_argument("--session", help="Session name (default: timestamp)")
    parser.add_argument(
        "--condition", action="append", default=[], help="key=value (repeatable)"
    )
    parser.add_argument("--protocol", type=Path, help="Protocol YAML")
    parser.add_argument("--dataset", default="nthu_ddd", help="Training dataset")
    parser.add_argument("--model", help="Model name (default: best on validation)")
    parser.add_argument("--model-source", choices=SOURCES, default="exported")
    parser.add_argument("--camera", type=int, help="Camera index (default: config)")
    parser.add_argument("--replay", nargs="+", type=Path, help="Frame lists to play")
    parser.add_argument("--frames-dir", type=Path, help="Root of replay frame paths")
    parser.add_argument("--replay-fps", type=float, default=30.0)
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--no-sound", action="store_true")
    parser.add_argument("--gpio", action="store_true")
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


class ProtocolTimeline:
    """Maps frame indices to protocol segments, restarting with calibration."""

    def __init__(self, scheduled: list[ScheduledSegment]) -> None:
        """Start the protocol at frame 0."""
        self.scheduled = scheduled
        self.offset = 0
        self.last_index = -1

    def segment(self, index: int) -> Segment | None:
        """The protocol segment a frame falls in (None past the end)."""
        local = index - self.offset
        for item in self.scheduled:
            if item.start_frame <= local < item.stop_frame:
                return item.segment
        return None

    def annotate(self, index: int) -> dict[str, Any]:
        """Log columns for a frame: protocol segment and ground truth."""
        self.last_index = index
        segment = self.segment(index)
        if segment is None:
            return {"segment": None, "truth_label": None}
        return {"segment": segment.name, "truth_label": segment.label}

    def prompt(self, index: int) -> str | None:
        """On-screen instruction for a frame."""
        segment = self.segment(index)
        return segment.prompt if segment is not None else None

    def restart(self) -> None:
        """Calibration restarts at the next frame; so does the protocol."""
        self.offset = self.last_index + 1

    def finished(self, index: int) -> bool:
        """True once the whole protocol has been run."""
        return index - self.offset >= self.scheduled[-1].stop_frame


def main(argv: list[str] | None = None) -> Path:
    """Run the field test and return its log directory.

    Raises:
        ValueError: If the subject is not fresh or the lighting tag is missing.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    conditions = parse_conditions(args.condition)
    required_tag = require(config, "evaluation.condition_column")
    if required_tag not in conditions:
        raise ValueError(f"Pass --condition {required_tag}=... (needed by Phase 8)")
    used = split_memberships(
        args.subject, resolve_path(require(config, "paths.splits_dir"))
    )
    if used:
        raise ValueError(
            f"{args.subject} is not a fresh subject: it is in {used}. A field test "
            "needs someone the models never saw."
        )
    protocol = load_protocol(
        resolve_path(args.protocol or require(config, "recording.protocol")),
        require(config, "calibration.duration_s"),
    )
    model_name, model = load_deploy_model(
        config, args.dataset, args.model, args.model_source
    )
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = resolve_path(require(config, "paths.reports_dir")) / "device" / stamp

    if args.replay:
        frames_dir = args.frames_dir or resolve_path(
            require(config, "datasets.nthu_ddd.frames_dir")
        )
        camera: FrameSource = ReplayCamera(read_frame_lists(args.replay, frames_dir))
        source = "replay:" + "+".join(p.stem for p in args.replay)
    else:
        index = (
            require(config, "recording.camera_index")
            if args.camera is None
            else args.camera
        )
        camera = open_camera(index)
        source = f"camera:{index}"
    outputs = build_outputs(config, sound=not args.no_sound, gpio=args.gpio)
    log = SessionLog()
    fps = args.replay_fps
    try:
        if not args.replay:
            fps = probe_fps(camera, require(config, "recording.probe_frames"), clock)
        timeline = ProtocolTimeline(schedule(protocol, fps))
        logger.info(
            "Field test %s/%s: %s at %.2f fps, protocol %s (%.0f s), model %s",
            args.subject,
            args.session or stamp,
            source,
            fps,
            protocol.name,
            protocol.duration_s,
            model_name,
        )

        def new_calibrator() -> LiveCalibrator:
            timeline.restart()
            return LiveCalibrator.from_config(config)

        with LandmarkExtractor.from_config(config) as extractor:
            pipeline = RealtimePipeline.from_config(
                config,
                extractor=extractor,
                model=model,
                alert=AlertController(AlertPolicy.from_config(config)),
                fps=fps,
            )
            log = run_live_session(
                camera,
                pipeline,
                outputs,
                clock=clock,
                new_calibrator=new_calibrator,
                max_attempts=require(config, "recording.max_calibration_attempts"),
                stop_when=timeline.finished,
                show=None if args.no_preview else show_frame,
                annotate=timeline.annotate,
                prompt=timeline.prompt,
            )
    finally:
        outputs.close()
        release = getattr(camera, "release", None)
        if release is not None:
            release()
        if not args.no_preview:
            cv2.destroyAllWindows()
        write_session_logs(
            log_dir,
            log,
            {
                "tag": "fresh_subject",
                "subject_id": args.subject,
                "session_id": args.session or stamp,
                "protocol": protocol.name,
                "fps": fps,
                "window_s": require(config, "windowing.window_s"),
                "model": model_name,
                "model_source": args.model_source,
                "dataset": args.dataset,
                "source": source,
                "conditions": conditions,
            },
        )
    return log_dir


if __name__ == "__main__":
    main()
