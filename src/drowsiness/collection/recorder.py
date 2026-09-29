"""Record a labeled session: camera frames to video, live calibration, metadata.

Time inside a session is *video time*: frame ``i`` is at
``frame_timestamp_ms(i, fps)``, exactly what Phase 1 assigns when it reads
the video back. The recorder first measures the camera's real frame rate and
writes the video at that rate, so video time tracks wall-clock time; real
capture times are also saved per frame for reference.

The first protocol segment is the live calibration. If it is rejected, the
partial recording is discarded and restarted (up to ``max_attempts``), so a
saved video always begins with its calibration window - the same window the
offline pipeline calibrates on.
"""

from __future__ import annotations

import bisect
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import pandas as pd

from drowsiness.calibration.live import LiveCalibrator
from drowsiness.collection.protocol import ScheduledSegment
from drowsiness.landmarks.extractor import FrameLandmarks
from drowsiness.landmarks.video import frame_timestamp_ms

logger = logging.getLogger(__name__)

Clock = Callable[[], float]


class FrameSource(Protocol):
    """A camera: ``read()`` returns ``(ok, bgr_frame)`` like cv2.VideoCapture."""

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Grab the next frame."""
        ...


class LiveExtractor(Protocol):
    """Per-frame landmark extractor (e.g. a video-mode LandmarkExtractor)."""

    def extract_frame(
        self, frame: np.ndarray, timestamp_ms: int, frame_index: int
    ) -> FrameLandmarks | None:
        """Landmarks for one frame, or None if no face."""
        ...

    def close(self) -> None:
        """Release resources."""
        ...


class RecorderUI(Protocol):
    """What the subject/operator sees and how they answer."""

    def show(self, frame: np.ndarray, lines: Sequence[str]) -> str | None:
        """Display a frame with status lines; return a pressed key, if any."""
        ...

    def ask_retry(
        self, reasons: Sequence[str], attempt: int, max_attempts: int
    ) -> bool:
        """Calibration was rejected: return True to try again."""
        ...


class HeadlessUI:
    """No window: logs segment prompts and always retries calibration."""

    def __init__(self) -> None:
        """Create a UI that shows nothing."""
        self._last: str | None = None

    def show(self, frame: np.ndarray, lines: Sequence[str]) -> str | None:
        """Log the first line whenever it changes; never reports a key."""
        if lines and lines[0] != self._last:
            self._last = lines[0]
            logger.info("%s", lines[0])
        return None

    def ask_retry(
        self, reasons: Sequence[str], attempt: int, max_attempts: int
    ) -> bool:
        """Always retry."""
        return True


class RecordingAborted(RuntimeError):
    """The operator quit during calibration; nothing was saved."""


@dataclass(frozen=True)
class SessionPaths:
    """Files of one recorded session."""

    video: Path
    frames_csv: Path
    meta_json: Path

    def existing(self) -> list[Path]:
        """Which of the files already exist."""
        return [p for p in (self.video, self.frames_csv, self.meta_json) if p.exists()]


def session_paths(root: str | Path, subject_id: str, session_id: str) -> SessionPaths:
    """``<root>/<subject>/<session>.avi`` plus ``.frames.csv`` and ``.session.json``.

    Raises:
        ValueError: If an ID is empty or contains a path separator.
    """
    for name, value in (("subject", subject_id), ("session", session_id)):
        if not value or "/" in value or "\\" in value or value in (".", ".."):
            raise ValueError(f"Invalid {name} ID: {value!r}")
    folder = Path(root) / subject_id
    return SessionPaths(
        video=folder / f"{session_id}.avi",
        frames_csv=folder / f"{session_id}.frames.csv",
        meta_json=folder / f"{session_id}.session.json",
    )


class SessionWriter:
    """Writes frames to an MJPG video and records their capture times."""

    def __init__(
        self,
        paths: SessionPaths,
        fps: float,
        frame_size: tuple[int, int],
        codec: str = "MJPG",
    ) -> None:
        """Open the video file.

        Args:
            paths: Where to write.
            fps: Video frame rate.
            frame_size: ``(width, height)`` of every frame.
            codec: FourCC code.

        Raises:
            FileExistsError: If any session file already exists.
            RuntimeError: If OpenCV cannot open the video for writing.
        """
        if paths.existing():
            raise FileExistsError(f"Session files already exist: {paths.existing()}")
        paths.video.parent.mkdir(parents=True, exist_ok=True)
        self.paths = paths
        self.frame_size = frame_size
        self._writer = cv2.VideoWriter(
            str(paths.video), cv2.VideoWriter_fourcc(*codec), fps, frame_size
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"Could not open {paths.video} for writing ({codec})")
        self._capture_ms: list[float] = []

    @property
    def frames(self) -> int:
        """Frames written so far."""
        return len(self._capture_ms)

    def measured_fps(self) -> float:
        """Frame rate implied by the recorded capture times (0 if < 2 frames)."""
        if self.frames < 2:
            return 0.0
        span_s = (self._capture_ms[-1] - self._capture_ms[0]) / 1000.0
        return (self.frames - 1) / span_s if span_s > 0 else 0.0

    def write(self, frame: np.ndarray, capture_ms: float) -> None:
        """Append one frame.

        Raises:
            ValueError: If the frame size differs from the video's.
        """
        height, width = frame.shape[:2]
        if (width, height) != self.frame_size:
            video_w, video_h = self.frame_size
            raise ValueError(f"Frame is {width}x{height}, video is {video_w}x{video_h}")
        self._writer.write(frame)
        self._capture_ms.append(capture_ms)

    def discard(self) -> None:
        """Close and delete everything written."""
        self._writer.release()
        for path in self.paths.existing():
            path.unlink()

    def finish(self, meta: dict[str, Any]) -> None:
        """Close the video and write the capture-time CSV and metadata JSON."""
        self._writer.release()
        pd.DataFrame(
            {"frame_index": np.arange(self.frames), "capture_ms": self._capture_ms}
        ).to_csv(self.paths.frames_csv, index=False)
        self.paths.meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def probe_fps(source: FrameSource, n_frames: int, clock: Clock) -> float:
    """Measure the camera's real frame rate over ``n_frames`` reads.

    Raises:
        RuntimeError: If the camera fails or the rate is implausible.
    """
    if n_frames < 2:
        raise ValueError("Need at least 2 frames to measure fps")
    times = []
    for _ in range(n_frames):
        ok, _frame = source.read()
        if not ok:
            raise RuntimeError("Camera returned no frame while measuring fps")
        times.append(clock())
    elapsed = times[-1] - times[0]
    fps = (n_frames - 1) / elapsed if elapsed > 0 else float("inf")
    if not 5 <= fps <= 120:
        raise RuntimeError(f"Implausible camera frame rate {fps:.1f} fps")
    return round(fps, 2)


def _segment_at(schedule: Sequence[ScheduledSegment], frame_index: int) -> int:
    starts = [s.start_frame for s in schedule]
    return max(0, bisect.bisect_right(starts, frame_index) - 1)


def run_recording(
    source: FrameSource,
    *,
    paths: SessionPaths,
    fps: float,
    frame_size: tuple[int, int],
    schedule: Sequence[ScheduledSegment],
    make_extractor: Callable[[], LiveExtractor],
    make_calibrator: Callable[[], LiveCalibrator],
    max_attempts: int,
    ui: RecorderUI,
    clock: Clock,
    session_info: dict[str, Any],
    codec: str = "MJPG",
) -> dict[str, Any]:
    """Record one session following ``schedule``; return its metadata.

    Args:
        source: Camera.
        paths: Output files (must not exist yet).
        fps: Video frame rate (normally measured with :func:`probe_fps`).
        frame_size: ``(width, height)``.
        schedule: Protocol segments on the frame timeline; the first is the
            calibration.
        make_extractor: Builds a fresh video-mode extractor per attempt.
        make_calibrator: Builds a fresh :class:`LiveCalibrator` per attempt.
        max_attempts: Calibration attempts before recording anyway (flagged).
        ui: Display and operator input.
        clock: Monotonic seconds, for capture times.
        session_info: Subject, session, conditions, etc. copied into the
            metadata.
        codec: Video FourCC.

    Returns:
        The metadata dict also written to ``paths.meta_json``.

    Raises:
        RecordingAborted: If the operator quits during calibration (nothing
            is kept).
    """
    total_frames = schedule[-1].stop_frame
    attempts: list[dict[str, Any]] = []
    t0 = clock()

    while True:
        attempt = len(attempts) + 1
        writer = SessionWriter(paths, fps, frame_size, codec)
        calibrator = make_calibrator()
        extractor = make_extractor()
        index = 0
        try:
            while not calibrator.complete:
                ok, frame = source.read()
                if not ok:
                    writer.discard()
                    raise RuntimeError("Camera stopped during calibration")
                writer.write(frame, (clock() - t0) * 1000.0)
                t_ms = frame_timestamp_ms(index, fps)
                landmarks = extractor.extract_frame(frame, t_ms, index)
                calibrator.add(t_ms, landmarks)
                total_s = calibrator.duration_ms / 1000
                face = "OK" if landmarks is not None else "NOT FOUND"
                lines = [
                    schedule[0].segment.prompt,
                    f"Calibration {t_ms / 1000:4.1f}/{total_s:.0f} s  "
                    f"attempt {attempt}/{max_attempts}  face {face}",
                ]
                if ui.show(frame, lines) == "q":
                    writer.discard()
                    raise RecordingAborted("Operator quit during calibration")
                index += 1
        finally:
            extractor.close()

        result = calibrator.result()
        attempts.append(result.to_dict())
        logger.info(
            "Calibration attempt %d: %s%s",
            attempt,
            "ACCEPTED" if result.is_acceptable else "REJECTED ",
            ", ".join(result.rejection_reasons),
        )
        if result.is_acceptable or attempt >= max_attempts:
            break
        writer.discard()
        if not ui.ask_retry(result.rejection_reasons, attempt, max_attempts):
            raise RecordingAborted("Operator declined to retry calibration")

    stopped_early = camera_failed = False
    while index < total_frames:
        ok, frame = source.read()
        if not ok:
            camera_failed = stopped_early = True
            logger.error("Camera stopped at frame %d; saving what was recorded", index)
            break
        writer.write(frame, (clock() - t0) * 1000.0)
        current = schedule[_segment_at(schedule, index)]
        elapsed = frame_timestamp_ms(index, fps) / 1000
        lines = [
            current.segment.prompt,
            f"{current.segment.name}  {elapsed:5.1f}/"
            f"{frame_timestamp_ms(total_frames, fps) / 1000:.0f} s  (q = stop)",
        ]
        index += 1
        if ui.show(frame, lines) == "q":
            stopped_early = True
            logger.warning("Stopped by operator at frame %d", index)
            break

    frames = writer.frames
    meta = {
        **session_info,
        "recorded_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "video": paths.video.name,
        "fps": fps,
        "measured_fps": round(writer.measured_fps(), 2),
        "frames": frames,
        "frame_size": list(frame_size),
        "calibration": attempts[-1],
        "calibration_attempts": attempts,
        "stopped_early": stopped_early,
        "camera_failed": camera_failed,
        "segments": [
            {
                "name": s.segment.name,
                "label": s.segment.label,
                "start_frame": min(s.start_frame, frames),
                "stop_frame": min(s.stop_frame, frames),
            }
            for s in schedule
        ],
    }
    writer.finish(meta)
    return meta
