"""Run the drowsiness detector live on a camera (laptop webcam or Jetson).

Calibrates on the driver for the first ``calibration.live_duration_s`` seconds
(look ahead, eyes open, keep still; rejected calibrations are retried), then
scores a rolling ``windowing.window_s`` window every ``windowing.step_s``
seconds with the Phase 10 exported model (only if its quantization check
passed; ``--model-source trained`` uses the original model for development)
and raises alerts through the
deterministic ``deploy.alert`` policy: on screen, by sound, and on GPIO pins
with ``--gpio`` (Jetson).

Writes ``<reports_dir>/device/<timestamp>/frames.csv`` (per-frame state and
per-stage latency: capture, landmarks, features, classify, alert) and
``summary.json`` (fps, latency statistics, calibration attempts, alerts).

With ``--replay`` it plays recorded frame lists instead of a camera (soak
tests and latency measurement without a person). ``--tag`` and
``--condition key=value`` label the run for the Phase 12 field-test summary.

Usage:
    python scripts/run_device.py [--dataset nthu_ddd] [--model NAME]
        [--camera 0 | --replay LIST.txt ... [--replay-fps 30] [--loop]]
        [--duration-s 600] [--tag NAME] [--condition lighting=day ...]
        [--no-preview] [--no-sound] [--gpio] [--esp32] [--ir] [--config PATH]

Keys in the preview window: q = quit, i = IR simulation on/off (laptop test of
the day/night switch: dim the room and watch the brightness and model).
"""

from __future__ import annotations

import argparse
import logging
import signal
import time
from datetime import datetime
from pathlib import Path

import cv2

from drowsiness.calibration.live import LiveCalibrator
from drowsiness.collection.labeling import parse_conditions
from drowsiness.collection.recorder import FrameSource, probe_fps
from drowsiness.config import load_config, require, resolve_path
from drowsiness.deploy import camera as camera_module
from drowsiness.deploy.alert import AlertController, AlertPolicy
from drowsiness.deploy.camera import ReplayCamera, read_frame_lists
from drowsiness.deploy.model import SOURCES, load_device_model
from drowsiness.deploy.outputs import build_outputs
from drowsiness.deploy.pipeline import RealtimePipeline
from drowsiness.deploy.session import (
    SessionLog,
    run_live_session,
    show_frame,
    write_session_logs,
)
from drowsiness.landmarks.extractor import LandmarkExtractor

logger = logging.getLogger("run_device")


def clock() -> float:
    """Monotonic seconds (replaceable in tests)."""
    return time.monotonic()


def open_camera(index: int) -> FrameSource:
    """Open the camera (replaceable in tests)."""
    return camera_module.open_camera(index)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset", default="nthu_ddd", help="Dataset the model was trained on"
    )
    parser.add_argument("--model", help="Model name (default: best on validation)")
    parser.add_argument(
        "--model-source",
        choices=SOURCES,
        default="exported",
        help="exported (gated by the quantization check) or trained (development)",
    )
    parser.add_argument("--camera", type=int, help="Camera index (default: config)")
    parser.add_argument(
        "--replay",
        nargs="+",
        type=Path,
        help="Frame-list files to play instead of a camera",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        help="Root of replay frame paths (default: datasets.nthu_ddd.frames_dir)",
    )
    parser.add_argument("--replay-fps", type=float, default=30.0, help="Replay rate")
    parser.add_argument("--loop", action="store_true", help="Loop the replay")
    parser.add_argument("--tag", default="adhoc", help="Run label (e.g. long_run)")
    parser.add_argument(
        "--condition",
        action="append",
        default=[],
        help="Condition tag key=value, e.g. lighting=night (repeatable)",
    )
    parser.add_argument("--duration-s", type=float, help="Stop after this long")
    parser.add_argument("--no-preview", action="store_true", help="No window")
    parser.add_argument(
        "--ir",
        action="store_true",
        help="Start with IR simulation on (monochrome frames); i toggles it",
    )
    parser.add_argument("--no-sound", action="store_true", help="No beeps")
    parser.add_argument("--gpio", action="store_true", help="Drive GPIO pins (Jetson)")
    parser.add_argument(
        "--esp32", action="store_true", help="Drive the ESP32 warning unit (Jetson)"
    )
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Run the detector until q, the duration limit, or camera end; return the log dir.

    Raises:
        FileNotFoundError: If no trained model is found (run run_train.py).
        RuntimeError: If the camera cannot be opened.
    """
    args = parse_args(argv)
    stop_requested = {"flag": False}

    def _request_stop(*_: object) -> None:
        stop_requested["flag"] = True

    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    model_name, model = load_device_model(
        config, args.dataset, args.model, args.model_source
    )
    conditions = parse_conditions(args.condition)
    camera_index = (
        require(config, "recording.camera_index")
        if args.camera is None
        else args.camera
    )
    if args.replay:
        frames_dir = args.frames_dir or resolve_path(
            require(config, "datasets.nthu_ddd.frames_dir")
        )
        source = "replay:" + "+".join(p.stem for p in args.replay)
    else:
        source = f"camera:{camera_index}"
    log_dir = (
        resolve_path(require(config, "paths.reports_dir"))
        / "device"
        / datetime.now().strftime("%Y%m%d-%H%M%S")
    )

    if args.replay:
        camera = ReplayCamera(read_frame_lists(args.replay, frames_dir), loop=args.loop)
    else:
        camera = open_camera(camera_index)
    outputs = build_outputs(
        config, sound=not args.no_sound, gpio=args.gpio, esp32=args.esp32
    )
    log = SessionLog()
    fps: float | None = None
    try:
        fps = (
            args.replay_fps
            if args.replay
            else probe_fps(camera, require(config, "recording.probe_frames"), clock)
        )
        logger.info(
            "%s at %.2f fps; model %s (%s, %s)",
            source,
            fps,
            model_name,
            args.model_source,
            args.dataset,
        )
        with LandmarkExtractor.from_config(config) as extractor:
            pipeline = RealtimePipeline.from_config(
                config,
                extractor=extractor,
                model=model,
                alert=AlertController(AlertPolicy.from_config(config)),
                fps=fps,
                calibrator=LiveCalibrator.from_config(config, live=True),
            )
            log = run_live_session(
                camera,
                pipeline,
                outputs,
                clock=clock,
                new_calibrator=lambda: LiveCalibrator.from_config(config, live=True),
                max_attempts=require(config, "recording.max_calibration_attempts"),
                duration_s=args.duration_s,
                stop_when=lambda _index: stop_requested["flag"],
                show=None if args.no_preview else show_frame,
                ir=args.ir,
                real_time=not args.replay,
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
                "model": model_name,
                "model_source": args.model_source,
                "dataset": args.dataset,
                "source": source,
                "tag": args.tag,
                "conditions": conditions,
                "fps": fps,
                "ir_sim_at_start": args.ir,
                "window_s": require(config, "windowing.window_s"),
            },
        )
    return log_dir


if __name__ == "__main__":
    main()
