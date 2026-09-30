"""Run the drowsiness detector live on a camera (laptop webcam or Jetson).

Calibrates on the driver for the first ``calibration.duration_s`` seconds
(look ahead, eyes open, keep still; rejected calibrations are retried), then
scores a rolling ``windowing.window_s`` window every ``windowing.step_s``
seconds with a model trained by run_train.py and raises alerts through the
deterministic ``deploy.alert`` policy: on screen, by sound, and on GPIO pins
with ``--gpio`` (Jetson).

Writes ``<reports_dir>/device/<timestamp>/frames.csv`` (per-frame state and
per-stage latency: capture, landmarks, features, classify, alert) and
``summary.json`` (fps, latency statistics, calibration attempts, alerts).

Usage:
    python scripts/run_device.py [--dataset nthu_ddd] [--model NAME]
        [--camera 0] [--duration-s 600] [--no-preview] [--no-sound] [--gpio]
        [--config PATH]

Keys in the preview window: q = quit.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from drowsiness.calibration.live import LiveCalibrator
from drowsiness.collection.recorder import FrameSource, probe_fps
from drowsiness.config import load_config, require, resolve_path
from drowsiness.deploy import camera as camera_module
from drowsiness.deploy.alert import AlertController, AlertLevel, AlertPolicy
from drowsiness.deploy.outputs import (
    AlertOutput,
    GpioOutput,
    LogOutput,
    MultiOutput,
    SoundOutput,
)
from drowsiness.deploy.pipeline import (
    CALIBRATING,
    CALIBRATION_FAILED,
    RUNNING,
    FrameResult,
    RealtimePipeline,
)
from drowsiness.landmarks.extractor import LandmarkExtractor
from drowsiness.models.ladder import load_trained_model

logger = logging.getLogger("run_device")
WINDOW = "Drowsiness detector"
STAGES = ("capture", "landmarks", "features", "classify", "alert")
LEVEL_COLORS = {  # BGR
    AlertLevel.NONE: (60, 170, 60),
    AlertLevel.WARNING: (0, 165, 255),
    AlertLevel.ALARM: (0, 0, 230),
}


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
    parser.add_argument("--camera", type=int, help="Camera index (default: config)")
    parser.add_argument("--duration-s", type=float, help="Stop after this long")
    parser.add_argument("--no-preview", action="store_true", help="No window")
    parser.add_argument("--no-sound", action="store_true", help="No beeps")
    parser.add_argument("--gpio", action="store_true", help="Drive GPIO pins (Jetson)")
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def build_outputs(config: dict[str, Any], args: argparse.Namespace) -> MultiOutput:
    """Log output always; sound unless --no-sound; GPIO with --gpio."""
    outputs: list[AlertOutput] = [LogOutput()]
    if not args.no_sound:
        sound = config["deploy"]["sound"]
        outputs.append(
            SoundOutput(
                warning_every_s=sound["warning_every_s"],
                alarm_every_s=sound["alarm_every_s"],
            )
        )
    if args.gpio:
        outputs.append(GpioOutput(**config["deploy"]["gpio"]))
    return MultiOutput(outputs)


def status_lines(
    result: FrameResult, last_score: float | None, fps: float
) -> list[str]:
    """Human-readable status for the preview window."""
    if result.phase == CALIBRATING:
        return [
            "CALIBRATING - look straight ahead, eyes open, keep still",
            f"{result.t_ms / 1000:5.1f} s   face "
            f"{'OK' if result.face else 'NOT FOUND'}",
        ]
    if result.phase == CALIBRATION_FAILED:
        return ["Calibration rejected - retrying, please face the camera"]
    score = "-" if last_score is None else f"{last_score:.2f}"
    ear = "-" if math.isnan(result.ear_norm) else f"{result.ear_norm:.2f}"
    closure = "-" if math.isnan(result.closure_s) else f"{result.closure_s:.1f} s"
    return [
        f"{result.level.name}   drowsiness score {score}",
        f"eye openness {ear}   eyes closed {closure}   {fps:.0f} fps",
    ]


def show(frame: np.ndarray, lines: list[str], level: AlertLevel) -> str | None:
    """Draw status on a copy of the frame; return a pressed key."""
    view = frame.copy()
    height, width = view.shape[:2]
    cv2.rectangle(view, (0, 0), (width, 70), LEVEL_COLORS[level], -1)
    for i, line in enumerate(lines):
        cv2.putText(
            view,
            line,
            (10, 28 + 30 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
    cv2.imshow(WINDOW, view)
    key = cv2.waitKey(1) & 0xFF
    return chr(key) if key != 0xFF else None


def summarize(rows: list[dict[str, Any]], extra: dict[str, Any]) -> dict[str, Any]:
    """Run statistics: fps from capture times, latency per stage, level shares."""
    frames = pd.DataFrame(rows)
    span_s = (
        (frames["wall_s"].iloc[-1] - frames["wall_s"].iloc[0]) if len(frames) > 1 else 0
    )
    latency = {}
    for stage in (*STAGES, "total"):
        column = frames[f"{stage}_ms"].dropna()
        if len(column):
            latency[stage] = {
                "mean_ms": float(column.mean()),
                "p95_ms": float(column.quantile(0.95)),
            }
    running = frames[frames["phase"] == RUNNING]
    return {
        **extra,
        "frames": len(frames),
        "duration_s": float(span_s),
        "sustained_fps": float((len(frames) - 1) / span_s) if span_s > 0 else 0.0,
        "latency": latency,
        "windows_scored": int(frames["score"].notna().sum()),
        "level_share": {
            level.name: (
                float((running["level"] == level.name).mean()) if len(running) else 0.0
            )
            for level in AlertLevel
        },
    }


def main(argv: list[str] | None = None) -> Path:
    """Run the detector until q, the duration limit, or camera end; return the log dir.

    Raises:
        FileNotFoundError: If no trained model is found (run run_train.py).
        RuntimeError: If the camera cannot be opened.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    model_name, model = load_trained_model(config, args.dataset, args.model)
    camera_index = (
        require(config, "recording.camera_index")
        if args.camera is None
        else args.camera
    )
    log_dir = (
        resolve_path(require(config, "paths.reports_dir"))
        / "device"
        / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    log_dir.mkdir(parents=True, exist_ok=False)

    camera = open_camera(camera_index)
    outputs = build_outputs(config, args)
    rows: list[dict[str, Any]] = []
    calibrations: list[dict[str, Any]] = []
    alert = AlertController(AlertPolicy.from_config(config))
    try:
        fps = probe_fps(camera, require(config, "recording.probe_frames"), clock)
        logger.info(
            "Camera %d at %.2f fps; model %s (%s)",
            camera_index,
            fps,
            model_name,
            args.dataset,
        )
        max_attempts = require(config, "recording.max_calibration_attempts")
        with LandmarkExtractor.from_config(config) as extractor:
            pipeline = RealtimePipeline.from_config(
                config, extractor=extractor, model=model, alert=alert, fps=fps
            )
            start = clock()
            last_score: float | None = None
            index = 0
            while args.duration_s is None or clock() - start < args.duration_s:
                tic = clock()
                ok, frame = camera.read()
                capture_ms = (clock() - tic) * 1000
                if not ok:
                    logger.warning("Camera returned no frame; stopping")
                    break
                result = pipeline.process(frame, index)
                if result.calibration is not None:
                    calibrations.append(result.calibration.to_dict())
                    if not result.calibration.is_acceptable:
                        logger.warning(
                            "Calibration rejected (%s)",
                            ", ".join(result.calibration.rejection_reasons),
                        )
                        if len(calibrations) >= max_attempts:
                            logger.error(
                                "Calibration failed %d times; stopping", max_attempts
                            )
                            break
                        pipeline.restart_calibration(LiveCalibrator.from_config(config))
                    else:
                        logger.info(
                            "Calibrated: baseline EAR %.3f",
                            result.calibration.ear_baseline,
                        )
                if result.score is not None:
                    last_score = result.score
                outputs.update(result.level, result.t_ms / 1000.0)

                total_ms = capture_ms + sum(result.latency_ms.values())
                rows.append(
                    {
                        "frame_index": index,
                        "t_ms": result.t_ms,
                        "wall_s": tic - start,
                        "phase": result.phase,
                        "face": result.face,
                        "ear_norm": result.ear_norm,
                        "closure_s": result.closure_s,
                        "score": result.score,
                        "level": result.level.name,
                        "capture_ms": capture_ms,
                        **{
                            f"{stage}_ms": result.latency_ms.get(stage, np.nan)
                            for stage in STAGES[1:]
                        },
                        "total_ms": total_ms,
                    }
                )
                if not args.no_preview:
                    recent = rows[-30:]
                    live_fps = (
                        (len(recent) - 1) / (recent[-1]["wall_s"] - recent[0]["wall_s"])
                        if len(recent) > 1
                        and recent[-1]["wall_s"] > recent[0]["wall_s"]
                        else 0.0
                    )
                    lines = status_lines(result, last_score, live_fps)
                    if show(frame, lines, result.level) == "q":
                        logger.info("Stopped by user")
                        break
                index += 1
    finally:
        outputs.close()
        release = getattr(camera, "release", None)
        if release is not None:
            release()
        if not args.no_preview:
            cv2.destroyAllWindows()
        if rows:
            pd.DataFrame(rows).to_csv(log_dir / "frames.csv", index=False)
            summary = summarize(
                rows,
                {
                    "model": model_name,
                    "dataset": args.dataset,
                    "camera_index": camera_index,
                    "calibrations": calibrations,
                    "alert_events": [
                        {
                            "t_s": e.t_s,
                            "from": e.old.name,
                            "to": e.new.name,
                            "reason": e.reason,
                        }
                        for e in alert.events
                    ],
                },
            )
            (log_dir / "summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            logger.info(
                "%d frames, %.1f fps sustained, %.1f ms/frame mean; logs in %s",
                summary["frames"],
                summary["sustained_fps"],
                summary["latency"].get("total", {}).get("mean_ms", float("nan")),
                log_dir,
            )
    return log_dir


if __name__ == "__main__":
    main()
