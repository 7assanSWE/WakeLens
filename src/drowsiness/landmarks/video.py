"""Run landmark extraction over a whole video file."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import pandas as pd

from drowsiness.landmarks.extractor import FrameLandmarks
from drowsiness.landmarks.table import frames_to_table

logger = logging.getLogger(__name__)


class FrameExtractor(Protocol):
    """Anything that maps one BGR frame to landmarks (e.g. LandmarkExtractor)."""

    def extract_frame(
        self, frame: np.ndarray, timestamp_ms: int, frame_index: int
    ) -> FrameLandmarks | None:
        """Return the frame's landmarks, or None if no face was found."""
        ...


@dataclass(frozen=True)
class ExtractionStats:
    """Per-video extraction summary.

    Attributes:
        video_path: Source video.
        fps: Frame rate used to compute timestamps.
        decoded_frames: Frames actually decoded from the file.
        detected_frames: Decoded frames in which a face was found.
        reported_frame_count: Frame count claimed by the container (may be
            inaccurate; compared against ``decoded_frames`` for a warning).
    """

    video_path: str
    fps: float
    decoded_frames: int
    detected_frames: int
    reported_frame_count: int

    @property
    def failed_frames(self) -> int:
        """Decoded frames with no detected face."""
        return self.decoded_frames - self.detected_frames

    @property
    def failure_rate(self) -> float:
        """Fraction of decoded frames with no detected face."""
        return self.failed_frames / self.decoded_frames

    def to_dict(self) -> dict[str, Any]:
        """Return the stats, including derived fields, as a JSON-ready dict."""
        return {
            **asdict(self),
            "failed_frames": self.failed_frames,
            "failure_rate": self.failure_rate,
        }


def frame_timestamp_ms(frame_index: int, fps: float) -> int:
    """Timestamp of a frame in whole milliseconds, derived from its index.

    Computed from the index rather than read from the container, whose
    per-frame timestamps are unreliable across codecs.
    """
    return round(frame_index * 1000.0 / fps)


def extract_video(
    video_path: str | Path,
    extractor: FrameExtractor,
    *,
    fps: float | None = None,
    warn_failure_rate: float = 0.2,
) -> tuple[pd.DataFrame, ExtractionStats]:
    """Extract landmarks from every frame of a video.

    Frames without a detected face are left out of the table (no
    interpolation here); how many were dropped is reported in the stats and
    logged. Use a fresh extractor per video, since video-mode tracking state
    and timestamps carry over between calls.

    Args:
        video_path: Video file readable by OpenCV.
        extractor: Frame extractor, typically a video-mode LandmarkExtractor.
        fps: Frame rate override; required if the container reports none.
        warn_failure_rate: Log a warning above this detection-failure rate.

    Returns:
        The landmark table and the extraction stats.

    Raises:
        FileNotFoundError: If the video does not exist.
        ValueError: If the video cannot be opened, has no usable frame rate,
            or yields no frames.
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"OpenCV could not open video: {video_path}")
    try:
        if fps is None:
            fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not fps > 0 or fps > 1000:
            raise ValueError(
                f"Unusable frame rate {fps} for {video_path}; pass fps explicitly"
            )
        reported = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        frames: list[FrameLandmarks] = []
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = extractor.extract_frame(
                frame, timestamp_ms=frame_timestamp_ms(index, fps), frame_index=index
            )
            if result is not None:
                frames.append(result)
            index += 1
    finally:
        capture.release()

    if index == 0:
        raise ValueError(f"No frames could be decoded from {video_path}")

    stats = ExtractionStats(
        video_path=str(video_path),
        fps=fps,
        decoded_frames=index,
        detected_frames=len(frames),
        reported_frame_count=reported,
    )
    if reported > 0 and reported != index:
        logger.warning(
            "%s: container reports %d frames but %d were decoded "
            "(truncated or corrupt file?)",
            video_path.name,
            reported,
            index,
        )
    level = logging.WARNING if stats.failure_rate > warn_failure_rate else logging.INFO
    logger.log(
        level,
        "%s: face detected in %d/%d frames (failure rate %.1f%%)",
        video_path.name,
        stats.detected_frames,
        stats.decoded_frames,
        100 * stats.failure_rate,
    )
    return frames_to_table(frames), stats
