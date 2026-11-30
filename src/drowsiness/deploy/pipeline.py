"""The real-time loop: frame in, alert level out.

Per frame: landmarks (Phase 1) -> geometry features (Phase 2) -> live
calibration for the first ``calibration.duration_s`` seconds (Phase 3),
then normalization against it -> a rolling window of ``window_s`` seconds
(Phase 4) -> every ``step_s`` seconds the window's statistics are scored by
the model (Phase 6), for display and logs. The alert level comes from the
eye-closure duration of each frame alone (see :mod:`drowsiness.deploy.alert`).
With a :class:`ModelSwitch`, the window's mean frame brightness picks the day
or the night model.

Time is video time, ``frame_timestamp_ms(frame_index, fps)``, as in the
offline pipeline, so a replay reproduces the offline windows exactly. A live
camera passes wall-clock time instead (``process(..., t_ms=...)``), so eye
closures and alerts are timed in real seconds even when frames are processed
more slowly than the camera delivers them. One deliberate difference from
offline: there a missing-face gap is held only if the whole gap is short (it
can see the gap's end); live, the last reading is held for the first
``max_gap_frames / fps`` seconds of any gap, then dropped.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from drowsiness.calibration.baseline import CalibrationResult
from drowsiness.calibration.live import LiveCalibrator
from drowsiness.deploy.alert import AlertController, AlertLevel
from drowsiness.deploy.model import ModelSwitch
from drowsiness.evaluation.switch import frame_brightness
from drowsiness.features.geometry import frame_features
from drowsiness.landmarks.extractor import FrameLandmarks
from drowsiness.landmarks.video import FrameExtractor, frame_timestamp_ms
from drowsiness.models.base import WindowClassifier
from drowsiness.windowing.windows import window_stats

CALIBRATING = "calibrating"
CALIBRATION_FAILED = "calibration_failed"
RUNNING = "running"
_ANGLES = ("yaw", "pitch", "roll")
_NAN_FEATURES = dict.fromkeys(
    ("ear_left", "ear_right", "ear", "mar", *_ANGLES), math.nan
)


@dataclass
class FrameResult:
    """What happened on one frame.

    Attributes:
        frame_index: Index since the pipeline started.
        t_ms: Video time of the frame.
        phase: ``calibrating``, ``calibration_failed`` or ``running``.
        face: Whether a face was detected.
        ear_norm: Normalized EAR (NaN before calibration or without a
            measurement).
        closure_s: Running eye-closure duration (NaN without a measurement).
        score: Model score if a window was scored on this frame, else None.
        level: Alert level after this frame.
        calibration: The calibration result, on the frame it completed.
        latency_ms: Time spent per stage on this frame.
        landmarks: The detected face (None if not detected), for display.
        features: Raw geometry of this frame - ``ear_left``, ``ear_right``,
            ``ear``, ``mar``, ``yaw``, ``pitch``, ``roll`` - in every phase
            (NaN without a face; while running, short gaps hold the last
            reading as in the scored window).
        perclos: Fraction of measured frames in the current rolling window
            with closed eyes (NaN before running or without measurements).
        calibration_elapsed_s: Seconds into the current calibration attempt
            (NaN outside calibration).
        calibration_total_s: Length of a calibration attempt in seconds.
        baseline: The accepted calibration in use (None until calibrated), so
            its values can be shown on every running frame.
        brightness: Mean gray level (0-255) of this frame.
        route: ``day`` or ``night`` when a :class:`ModelSwitch` scored a
            window on this frame, else None.
    """

    frame_index: int
    t_ms: int
    phase: str
    face: bool
    ear_norm: float = math.nan
    closure_s: float = math.nan
    score: float | None = None
    level: AlertLevel = AlertLevel.NONE
    calibration: CalibrationResult | None = None
    latency_ms: dict[str, float] = field(default_factory=dict)
    landmarks: FrameLandmarks | None = None
    features: dict[str, float] = field(default_factory=dict)
    perclos: float = math.nan
    calibration_elapsed_s: float = math.nan
    calibration_total_s: float = math.nan
    baseline: CalibrationResult | None = None
    brightness: float = math.nan
    route: str | None = None


class RealtimePipeline:
    """Stateful per-frame processor for one driving session."""

    def __init__(
        self,
        *,
        extractor: FrameExtractor,
        calibrator: LiveCalibrator,
        model: WindowClassifier | ModelSwitch,
        alert: AlertController,
        fps: float,
        window_s: float,
        step_s: float,
        closed_threshold: float,
        max_blink_s: float,
        max_gap_frames: int,
    ) -> None:
        """Wire the stages together (see the module docstring)."""
        self.extractor = extractor
        self.calibrator = calibrator
        self.model = model
        self.alert = alert
        self.fps = fps
        self.window_frames = round(window_s * fps)
        self.step_frames = round(step_s * fps)
        if self.window_frames < 2 or self.step_frames < 1:
            raise ValueError("Window must span >= 2 frames and step >= 1 frame")
        self.closed_threshold = closed_threshold
        self.max_blink_s = max_blink_s

        self.phase = CALIBRATING
        self.calibration: CalibrationResult | None = None
        self._calibration_start_ms: int | None = None
        self._buffer: deque[dict[str, Any]] = deque(maxlen=self.window_frames)
        self._running_frames = 0
        self._last: dict[str, float] | None = None
        self._last_face_ms = 0
        self._last_t_ms: int | None = None
        # Half a frame of slack: video timestamps are rounded to whole ms.
        self.max_gap_ms = (max_gap_frames + 0.5) * 1000.0 / fps
        self._closure_start_ms: float | None = None

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        *,
        extractor: FrameExtractor,
        model: WindowClassifier | ModelSwitch,
        alert: AlertController,
        fps: float,
        calibrator: LiveCalibrator | None = None,
    ) -> RealtimePipeline:
        """Build with the config's calibration, windowing and feature settings.

        ``calibrator`` defaults to one from the ``calibration`` section.
        """
        return cls(
            extractor=extractor,
            calibrator=calibrator or LiveCalibrator.from_config(config),
            model=model,
            alert=alert,
            fps=fps,
            window_s=config["windowing"]["window_s"],
            step_s=config["windowing"]["step_s"],
            closed_threshold=config["features"]["ear_norm_closed_threshold"],
            max_blink_s=config["features"]["blink_max_s"],
            max_gap_frames=config["features"]["max_gap_frames"],
        )

    def restart_calibration(self, calibrator: LiveCalibrator) -> None:
        """Start calibrating again after a rejection (e.g. operator retry).

        The new calibration window starts at the next processed frame.
        """
        self.calibrator = calibrator
        self._calibration_start_ms = None
        self.phase = CALIBRATING

    def _features(
        self, landmarks: FrameLandmarks | None, t_ms: int
    ) -> tuple[dict[str, float], bool, bool]:
        """Geometry for this frame with the live gap policy: (values, face, held)."""
        if landmarks is not None:
            values = frame_features(landmarks)
            self._last, self._last_face_ms = values, t_ms
            return values, True, False
        if self._last is not None and t_ms - self._last_face_ms <= self.max_gap_ms:
            return self._last, False, True
        return dict(_NAN_FEATURES), False, False

    def process(
        self, frame: np.ndarray, frame_index: int, t_ms: int | None = None
    ) -> FrameResult:
        """Run one frame through every stage.

        Args:
            frame: BGR image.
            frame_index: Index since the pipeline started.
            t_ms: The frame's time; None = video time from ``frame_index``
                and ``fps``. Raised to 1 ms past the previous frame if needed,
                since landmark tracking needs strictly increasing times.
        """
        if t_ms is None:
            t_ms = frame_timestamp_ms(frame_index, self.fps)
        if self._last_t_ms is not None and t_ms <= self._last_t_ms:
            t_ms = self._last_t_ms + 1
        self._last_t_ms = t_ms
        tic = time.perf_counter()
        landmarks = self.extractor.extract_frame(frame, t_ms, frame_index)
        latency = {"landmarks": (time.perf_counter() - tic) * 1000}
        result = FrameResult(frame_index, t_ms, self.phase, landmarks is not None)
        result.landmarks = landmarks
        result.brightness = frame_brightness(frame)
        result.calibration_total_s = self.calibrator.duration_ms / 1000.0
        result.features = (
            frame_features(landmarks) if landmarks is not None else dict(_NAN_FEATURES)
        )

        if self.phase == CALIBRATION_FAILED:
            result.level = self.alert.level
            result.latency_ms = latency
            return result
        if self.phase == CALIBRATING:
            if self._calibration_start_ms is None:
                self._calibration_start_ms = t_ms
            result.calibration_elapsed_s = (t_ms - self._calibration_start_ms) / 1000
            # The calibrator's window is measured from where calibration began.
            if self.calibrator.add(t_ms - self._calibration_start_ms, landmarks):
                self.calibration = self.calibrator.result()
                self.phase = (
                    RUNNING if self.calibration.is_acceptable else CALIBRATION_FAILED
                )
                result.calibration = self.calibration
            if self.phase != RUNNING:
                result.latency_ms = latency
                return result
            result.phase = RUNNING  # this frame opens the running phase
            result.calibration_elapsed_s = math.nan

        result.baseline = self.calibration

        tic = time.perf_counter()
        values, face, held = self._features(landmarks, t_ms)
        ear_norm = values["ear"] / self.calibration.ear_baseline
        if math.isnan(ear_norm):
            closure_s, self._closure_start_ms = math.nan, None
        elif ear_norm < self.closed_threshold:
            if self._closure_start_ms is None:
                self._closure_start_ms = t_ms
            closure_s = (t_ms - self._closure_start_ms) / 1000.0
        else:
            closure_s, self._closure_start_ms = 0.0, None
        self._buffer.append(
            {
                "timestamp_ms": t_ms,
                "face_detected": face,
                "held": held,
                "ear_norm": ear_norm,
                "mar_delta": values["mar"] - self.calibration.mar_baseline,
                **{a: values[a] for a in _ANGLES},
                "closure_norm_s": closure_s,
                "brightness": result.brightness,
            }
        )
        self._running_frames += 1
        latency["features"] = (time.perf_counter() - tic) * 1000

        tic = time.perf_counter()
        n = self._running_frames
        if n >= self.window_frames and (n - self.window_frames) % self.step_frames == 0:
            buffer = pd.DataFrame(list(self._buffer))
            model = self.model
            if isinstance(model, ModelSwitch):
                result.route, model = model.choose(float(buffer["brightness"].mean()))
            if getattr(model, "needs_sequence", False):
                # Sequence models (the temporal CNN) read the raw window.
                result.score = float(model.predict_frames(buffer, self.fps))
            else:
                stats = window_stats(
                    buffer,
                    closed_threshold=self.closed_threshold,
                    max_blink_s=self.max_blink_s,
                )
                result.score = float(model.predict(stats))
        latency["classify"] = (time.perf_counter() - tic) * 1000

        tic = time.perf_counter()
        t_s = t_ms / 1000.0
        self.alert.on_frame(t_s, closure_s)
        latency["alert"] = (time.perf_counter() - tic) * 1000

        result.face = face
        result.features = dict(values)
        window_ear = np.array([row["ear_norm"] for row in self._buffer])
        measured = window_ear[~np.isnan(window_ear)]
        result.perclos = (
            float(np.mean(measured < self.closed_threshold))
            if measured.size
            else math.nan
        )
        result.ear_norm = ear_norm
        result.closure_s = closure_s
        result.level = self.alert.level
        result.latency_ms = latency
        return result
