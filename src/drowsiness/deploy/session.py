"""One live detection session: the camera loop, its logs, and their summary.

Shared by run_device.py (free running) and run_field_test.py (a scripted
protocol with prompts and ground-truth labels per frame).
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from drowsiness.calibration.live import LiveCalibrator
from drowsiness.collection.recorder import Clock, FrameSource
from drowsiness.deploy.alert import AlertLevel
from drowsiness.deploy.camera import simulate_ir
from drowsiness.deploy.model import ModelSwitch
from drowsiness.deploy.outputs import AlertOutput
from drowsiness.deploy.pipeline import (
    CALIBRATING,
    CALIBRATION_FAILED,
    RUNNING,
    FrameResult,
    RealtimePipeline,
)

logger = logging.getLogger(__name__)

WINDOW = "Drowsiness detector"
STAGES = ("capture", "landmarks", "features", "classify", "alert")
LEVEL_COLORS = {  # BGR
    AlertLevel.NONE: (60, 170, 60),
    AlertLevel.WARNING: (0, 165, 255),
    AlertLevel.ALARM: (0, 0, 230),
}

ShowFn = Callable[[np.ndarray, list[str], AlertLevel], "str | None"]
IR_KEY = "i"


@dataclass
class SessionLog:
    """Everything recorded during a session."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    calibrations: list[dict[str, Any]] = field(default_factory=list)
    alert_events: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str = ""


def progress_bar(fraction: float, width: int = 20) -> str:
    """A text progress bar such as ``[#####...............]  25%``."""
    fraction = min(max(fraction, 0.0), 1.0)
    filled = round(fraction * width)
    return f"[{'#' * filled}{'.' * (width - filled)}] {fraction:4.0%}"


def calibration_progress(result: FrameResult) -> str:
    """``12.3 / 30 s [######..............]  41%`` for a calibrating frame."""
    elapsed, total = result.calibration_elapsed_s, result.calibration_total_s
    if math.isnan(elapsed) or not total > 0:
        return ""
    return f"{elapsed:4.1f} / {total:.0f} s {progress_bar(elapsed / total)}"


def baseline_line(result: FrameResult) -> str:
    """The calibrated baseline values, e.g. ``baseline EAR 0.281   MAR 0.312``."""
    if result.baseline is None:
        return ""
    return (
        f"baseline EAR {result.baseline.ear_baseline:.3f}   "
        f"MAR {result.baseline.mar_baseline:.3f}"
    )


def status_lines(
    result: FrameResult,
    last_score: float | None,
    fps: float,
    last_route: str | None = None,
) -> list[str]:
    """Human-readable status for the preview window."""
    if result.phase == CALIBRATING:
        return [
            "CALIBRATING - look straight ahead, eyes open, keep still",
            f"{calibration_progress(result)}   face "
            f"{'OK' if result.face else 'NOT FOUND'}",
        ]
    if result.phase == CALIBRATION_FAILED:
        return ["Calibration rejected - retrying, please face the camera"]
    score = "-" if last_score is None else f"{last_score:.2f}"
    ear = "-" if math.isnan(result.ear_norm) else f"{result.ear_norm:.2f}"
    closure = "-" if math.isnan(result.closure_s) else f"{result.closure_s:.1f} s"
    model = "" if last_route is None else f"   {last_route} model"
    lines = [
        f"{result.level.name}   drowsiness score {score}{model}",
        f"eye openness {ear}   eyes closed {closure}   {fps:.0f} fps",
    ]
    if result.baseline is not None:
        lines.append(baseline_line(result))
    return lines


def camera_line(result: FrameResult, ir: bool, cut: float | None) -> str:
    """IR simulation state and frame brightness (against the switch cut)."""
    brightness = "-" if math.isnan(result.brightness) else f"{result.brightness:.0f}"
    night = "" if cut is None else f" (night model below {cut:.0f})"
    return f"IR sim {'ON' if ir else 'off'} [{IR_KEY}]   brightness {brightness}{night}"


def show_frame(frame: np.ndarray, lines: list[str], level: AlertLevel) -> str | None:
    """Draw status on a copy of the frame in an OpenCV window; return a key."""
    view = frame.copy()
    width = view.shape[1]
    cv2.rectangle(view, (0, 0), (width, 40 + 30 * len(lines)), LEVEL_COLORS[level], -1)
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


def run_live_session(
    camera: FrameSource,
    pipeline: RealtimePipeline,
    outputs: AlertOutput,
    *,
    clock: Clock,
    new_calibrator: Callable[[], LiveCalibrator],
    max_attempts: int,
    duration_s: float | None = None,
    frame_limit: int | None = None,
    stop_when: Callable[[int], bool] | None = None,
    show: ShowFn | None = None,
    annotate: Callable[[int], dict[str, Any]] | None = None,
    prompt: Callable[[int], str | None] | None = None,
    ir: bool = False,
    real_time: bool = False,
) -> SessionLog:
    """Run the camera through the pipeline until a stop condition.

    Stops on the operator's ``q``, ``duration_s`` of wall time,
    ``frame_limit`` frames, the camera running out, or ``max_attempts``
    rejected calibrations (each rejection restarts calibration).

    Args:
        camera: Frame source.
        pipeline: A fresh pipeline (its alert controller is logged).
        outputs: Alert outputs, updated every frame.
        clock: Monotonic seconds.
        new_calibrator: Builds a calibrator for a retry.
        max_attempts: Calibration attempts before giving up.
        duration_s: Wall-time limit.
        frame_limit: Frame-count limit.
        stop_when: Called with the next frame index; True stops the session.
        show: Preview callback ``(frame, lines, level) -> key``; None = headless.
        annotate: Extra columns for each frame's log row (e.g. ground truth).
        prompt: Instruction line shown above the status for a frame.
        ir: Start with IR simulation on (:func:`simulate_ir` on every frame);
            the ``i`` key in the preview toggles it.
        real_time: Time frames by ``clock`` (a live camera) instead of by
            frame index and fps (a replay), so alert durations are real
            seconds even if frames are processed more slowly than captured.
    """
    log = SessionLog()
    start = clock()
    last_score: float | None = None
    last_route: str | None = None
    model = pipeline.model
    cut = model.cut if isinstance(model, ModelSwitch) else None
    index = 0
    while True:
        if duration_s is not None and clock() - start >= duration_s:
            log.stop_reason = "duration reached"
            break
        if frame_limit is not None and index >= frame_limit:
            log.stop_reason = "frame limit reached"
            break
        if stop_when is not None and stop_when(index):
            log.stop_reason = "finished"
            break
        tic = clock()
        ok, frame = camera.read()
        capture_ms = (clock() - tic) * 1000
        if not ok:
            log.stop_reason = "camera returned no frame"
            break
        if ir:
            frame = simulate_ir(frame)
        t_ms = round((tic - start) * 1000) if real_time else None
        result = pipeline.process(frame, index, t_ms)
        if result.calibration is not None:
            log.calibrations.append(result.calibration.to_dict())
            if not result.calibration.is_acceptable:
                logger.warning(
                    "Calibration rejected (%s)",
                    ", ".join(result.calibration.rejection_reasons),
                )
                if len(log.calibrations) >= max_attempts:
                    log.stop_reason = f"calibration failed {max_attempts} times"
                    break
                pipeline.restart_calibration(new_calibrator())
            else:
                logger.info(
                    "Calibrated: baseline EAR %.3f", result.calibration.ear_baseline
                )
                # Optional hook (the ESP32 plays its "ready" pattern).
                on_calibrated = getattr(outputs, "on_calibrated", None)
                if on_calibrated is not None:
                    on_calibrated()
        if result.score is not None:
            last_score = result.score
        if result.route is not None:
            last_route = result.route
        outputs.update(result.level, result.t_ms / 1000.0)

        log.rows.append(
            {
                "frame_index": index,
                "t_ms": result.t_ms,
                "wall_s": tic - start,
                "phase": result.phase,
                "face": result.face,
                "ear_norm": result.ear_norm,
                "closure_s": result.closure_s,
                "score": result.score,
                "route": result.route,
                "brightness": result.brightness,
                "ir_sim": ir,
                "level": result.level.name,
                "capture_ms": capture_ms,
                **{
                    f"{stage}_ms": result.latency_ms.get(stage, np.nan)
                    for stage in STAGES[1:]
                },
                "total_ms": capture_ms + sum(result.latency_ms.values()),
                **(annotate(index) if annotate is not None else {}),
            }
        )
        if show is not None:
            recent = log.rows[-30:]
            span = recent[-1]["wall_s"] - recent[0]["wall_s"]
            live_fps = (len(recent) - 1) / span if span > 0 else 0.0
            lines = status_lines(result, last_score, live_fps, last_route)
            lines.append(camera_line(result, ir, cut))
            line = prompt(index) if prompt is not None else None
            if line:
                lines = [line, *lines]
            key = show(frame, lines, result.level)
            if key == "q":
                log.stop_reason = "stopped by user"
                break
            if key == IR_KEY:
                ir = not ir
                logger.info("IR simulation %s", "on" if ir else "off")
        index += 1

    log.alert_events = [
        {"t_s": e.t_s, "from": e.old.name, "to": e.new.name, "reason": e.reason}
        for e in pipeline.alert.events
    ]
    logger.info("Session ended: %s", log.stop_reason)
    return log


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


def write_session_logs(
    log_dir: Path, log: SessionLog, extra: dict[str, Any]
) -> dict[str, Any] | None:
    """Write ``frames.csv`` and ``summary.json``; return the summary (None if empty)."""
    if not log.rows:
        return None
    log_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log.rows).to_csv(log_dir / "frames.csv", index=False)
    summary = summarize(
        log.rows,
        {
            **extra,
            "stop_reason": log.stop_reason,
            "calibrations": log.calibrations,
            "alert_events": log.alert_events,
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
    return summary
