"""Live test of the detector on a laptop camera, with every metric visible.

Runs exactly the device pipeline (landmarks -> features -> calibration ->
rolling window -> model -> alert logic), and additionally:

- draws the landmarks the features come from on your face (eyes green,
  inner lips cyan, head-pose points yellow) in the preview window;
- prints a line to the terminal every ``--print-every-s`` seconds:
  EAR (left / right / mean / normalized), PERCLOS, eye-closure time, MAR,
  yaw / pitch / roll, the last drowsiness score and the alert level.

The first ``calibration.live_duration_s`` seconds calibrate on you: look straight
ahead with eyes open and keep still. Raw EAR, MAR and head pose show from the
first frame; normalized EAR, PERCLOS, closure time and scores after
calibration. Keys in the window: q = quit, c = recalibrate.

Usage:
    python scripts/live_monitor.py [--camera 0] [--print-every-s 0.5]
        [--dataset nthu_ddd] [--model NAME] [--model-source exported|trained]
        [--no-sound] [--no-preview] [--duration-s N]
        [--replay LIST.txt ... [--frames-dir DIR] [--replay-fps 30]]
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2

from drowsiness.calibration.live import LiveCalibrator
from drowsiness.collection.recorder import FrameSource, probe_fps
from drowsiness.config import load_config, require, resolve_path
from drowsiness.deploy import camera as camera_module
from drowsiness.deploy.alert import AlertController, AlertPolicy
from drowsiness.deploy.camera import ReplayCamera, read_frame_lists
from drowsiness.deploy.model import SOURCES, load_device_model
from drowsiness.deploy.outputs import build_outputs
from drowsiness.deploy.overlay import draw_landmarks, format_metrics
from drowsiness.deploy.pipeline import CALIBRATING, RealtimePipeline
from drowsiness.deploy.session import LEVEL_COLORS, status_lines
from drowsiness.landmarks.extractor import LandmarkExtractor

logger = logging.getLogger("live_monitor")
WINDOW = "Drowsiness live monitor (q = quit, c = recalibrate)"


def clock() -> float:
    """Monotonic seconds (replaceable in tests)."""
    return time.monotonic()


def open_camera(index: int) -> FrameSource:
    """Open the camera (replaceable in tests)."""
    return camera_module.open_camera(index)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--camera", type=int, help="Camera index (default: config)")
    parser.add_argument(
        "--print-every-s", type=float, default=0.5, help="Terminal line interval"
    )
    parser.add_argument("--dataset", default="nthu_ddd", help="Training dataset")
    parser.add_argument("--model", help="Model name (default: best on validation)")
    parser.add_argument("--model-source", choices=SOURCES, default="exported")
    parser.add_argument("--no-sound", action="store_true", help="No beeps")
    parser.add_argument("--no-preview", action="store_true", help="Terminal only")
    parser.add_argument("--duration-s", type=float, help="Stop after this long")
    parser.add_argument("--replay", nargs="+", type=Path, help="Frame lists to play")
    parser.add_argument("--frames-dir", type=Path, help="Root of replay frame paths")
    parser.add_argument("--replay-fps", type=float, default=30.0)
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def show(
    view: cv2.typing.MatLike, banner: list[str], metrics: str, level: int
) -> str | None:
    """Banner on top, metrics at the bottom; return a pressed key."""
    height, width = view.shape[:2]
    cv2.rectangle(view, (0, 0), (width, 18 + 26 * len(banner)), LEVEL_COLORS[level], -1)
    for i, line in enumerate(banner):
        cv2.putText(
            view,
            line,
            (8, 22 + 26 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
    parts = [p.strip() for p in metrics.split("|")]
    rows = [" | ".join(parts[i : i + 3]) for i in range(0, len(parts), 3)]
    top = height - 8 - 20 * len(rows)
    cv2.rectangle(view, (0, top - 16), (width, height), (0, 0, 0), -1)
    for i, row in enumerate(rows):
        cv2.putText(
            view,
            row,
            (8, top + 20 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
        )
    cv2.imshow(WINDOW, view)
    key = cv2.waitKey(1) & 0xFF
    return chr(key) if key != 0xFF else None


def main(argv: list[str] | None = None) -> int:
    """Run the live monitor; return the number of frames processed."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    model_name, model = load_device_model(
        config, args.dataset, args.model, args.model_source
    )
    if args.replay:
        frames_dir = args.frames_dir or resolve_path(
            require(config, "datasets.nthu_ddd.frames_dir")
        )
        camera: FrameSource = ReplayCamera(read_frame_lists(args.replay, frames_dir))
    else:
        index = (
            require(config, "recording.camera_index")
            if args.camera is None
            else args.camera
        )
        camera = open_camera(index)
    outputs = build_outputs(config, sound=not args.no_sound, gpio=False)
    frames = 0
    try:
        fps = (
            args.replay_fps
            if args.replay
            else probe_fps(camera, require(config, "recording.probe_frames"), clock)
        )
        logger.info(
            "Model %s (%s) at %.1f fps. Look straight ahead, eyes open, for %s s to "
            "calibrate.",
            model_name,
            args.model_source,
            fps,
            require(config, "calibration.live_duration_s"),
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
            start = clock()
            last_print: float | None = None
            last_score: float | None = None
            while args.duration_s is None or clock() - start < args.duration_s:
                ok, frame = camera.read()
                if not ok:
                    logger.info("Camera returned no frame; stopping")
                    break
                now = clock()
                # A live camera is timed by the clock; a replay by its fps.
                t_ms = None if args.replay else round((now - start) * 1000)
                result = pipeline.process(frame, frames, t_ms)
                frames += 1
                if result.calibration is not None:
                    c = result.calibration
                    if c.is_acceptable:
                        logger.info(
                            "Calibrated: baseline EAR %.3f, MAR %.3f",
                            c.ear_baseline,
                            c.mar_baseline,
                        )
                    else:
                        logger.warning(
                            "Calibration rejected (%s); retrying - face the camera, "
                            "eyes open, keep still",
                            ", ".join(c.rejection_reasons),
                        )
                        pipeline.restart_calibration(
                            LiveCalibrator.from_config(config, live=True)
                        )
                if result.score is not None:
                    last_score = result.score
                outputs.update(result.level, result.t_ms / 1000.0)

                line = format_metrics(result, last_score)
                if last_print is None or now - last_print >= args.print_every_s:
                    print(line, flush=True)
                    last_print = now
                if not args.no_preview:
                    fps_live = frames / max(now - start, 1e-6)
                    key = show(
                        draw_landmarks(frame, result.landmarks),
                        status_lines(result, last_score, fps_live),
                        line,
                        result.level,
                    )
                    if key == "q":
                        break
                    if key == "c" and result.phase != CALIBRATING:
                        logger.info("Recalibrating: look straight ahead, eyes open")
                        pipeline.restart_calibration(
                            LiveCalibrator.from_config(config, live=True)
                        )
    finally:
        outputs.close()
        release = getattr(camera, "release", None)
        if release is not None:
            release()
        if not args.no_preview:
            cv2.destroyAllWindows()
    logger.info("Processed %d frames", frames)
    return frames


if __name__ == "__main__":
    main()
