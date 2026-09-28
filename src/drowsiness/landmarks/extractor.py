"""Per-frame face-landmark extraction with MediaPipe FaceLandmarker."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Protocol

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from drowsiness.config import require, resolve_path
from drowsiness.landmarks.indices import GROUPS, LANDMARK_SUBSET

NUM_FACE_MESH_LANDMARKS = 478
_SUBSET_POSITION = {index: pos for pos, index in enumerate(LANDMARK_SUBSET)}

RunningMode = Literal["video", "image"]


class NormalizedPoint(Protocol):
    """Anything with normalized ``x``, ``y``, ``z`` (MediaPipe NormalizedLandmark)."""

    x: float
    y: float
    z: float


@dataclass(frozen=True)
class FrameLandmarks:
    """Landmarks for one frame in which a face was detected.

    Attributes:
        frame_index: Zero-based index of the frame in its video.
        timestamp_ms: Frame timestamp in milliseconds from the start of the video.
        image_width: Frame width in pixels.
        image_height: Frame height in pixels.
        points: Array of shape ``(len(LANDMARK_SUBSET), 3)`` with pixel ``x``,
            ``y`` and ``z`` (MediaPipe's relative depth scaled by image width),
            row-aligned with :data:`LANDMARK_SUBSET`.
        transform: ``(4, 4)`` facial transformation matrix (head pose relative
            to MediaPipe's canonical face model).
        detection_confidence: Face detection score, or ``None`` when the model
            does not report one. MediaPipe FaceLandmarker does not expose a
            per-face score; a returned face only guarantees the score passed
            ``min_presence_confidence``.
    """

    frame_index: int
    timestamp_ms: int
    image_width: int
    image_height: int
    points: np.ndarray
    transform: np.ndarray
    detection_confidence: float | None

    def point(self, index: int) -> np.ndarray:
        """Return the ``(x, y, z)`` pixel coordinates of one face-mesh landmark.

        Args:
            index: Face-mesh landmark index; must be in :data:`LANDMARK_SUBSET`.

        Raises:
            KeyError: If the landmark was not kept by the extractor.
        """
        if index not in _SUBSET_POSITION:
            raise KeyError(f"Landmark {index} is not in LANDMARK_SUBSET")
        return self.points[_SUBSET_POSITION[index]]

    def group(self, name: str) -> np.ndarray:
        """Return the points of a named group (see ``indices.GROUPS``) in order.

        Args:
            name: Group name such as ``"right_eye"`` or ``"mouth"``.

        Returns:
            Array of shape ``(len(group), 3)``.
        """
        return np.stack([self.point(i) for i in GROUPS[name]])


def validate_frame(frame: Any) -> None:  # noqa: ANN401
    """Raise if ``frame`` is not a non-empty ``HxWx3`` uint8 BGR image.

    Raises:
        ValueError: Describing what is wrong with the frame.
    """
    if not isinstance(frame, np.ndarray):
        raise ValueError(f"Frame must be a numpy array, got {type(frame).__name__}")
    if frame.dtype != np.uint8:
        raise ValueError(f"Frame must be uint8, got {frame.dtype}")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Frame must have shape HxWx3, got {frame.shape}")
    if frame.shape[0] == 0 or frame.shape[1] == 0:
        raise ValueError(f"Frame is empty: shape {frame.shape}")


def landmarks_to_frame(
    face_landmarks: Sequence[NormalizedPoint],
    transform: np.ndarray,
    *,
    frame_index: int,
    timestamp_ms: int,
    image_width: int,
    image_height: int,
    detection_confidence: float | None = None,
) -> FrameLandmarks:
    """Convert one face's normalized landmarks into a :class:`FrameLandmarks`.

    Args:
        face_landmarks: The full face-mesh landmark list for one face.
        transform: ``(4, 4)`` facial transformation matrix.
        frame_index: Zero-based frame index.
        timestamp_ms: Frame timestamp in milliseconds.
        image_width: Frame width in pixels.
        image_height: Frame height in pixels.
        detection_confidence: Face score if known, else ``None``.

    Raises:
        ValueError: If the landmark list or transform has the wrong size.
    """
    if len(face_landmarks) < NUM_FACE_MESH_LANDMARKS:
        raise ValueError(
            f"Expected {NUM_FACE_MESH_LANDMARKS} landmarks, got {len(face_landmarks)}"
        )
    transform = np.asarray(transform, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError(f"Transform must be 4x4, got {transform.shape}")

    scale = np.array([image_width, image_height, image_width], dtype=np.float64)
    points = (
        np.array(
            [
                (face_landmarks[i].x, face_landmarks[i].y, face_landmarks[i].z)
                for i in LANDMARK_SUBSET
            ],
            dtype=np.float64,
        )
        * scale
    )
    return FrameLandmarks(
        frame_index=frame_index,
        timestamp_ms=timestamp_ms,
        image_width=image_width,
        image_height=image_height,
        points=points,
        transform=transform,
        detection_confidence=detection_confidence,
    )


class LandmarkExtractor:
    """Wraps MediaPipe FaceLandmarker to produce :class:`FrameLandmarks`.

    Use as a context manager, or call :meth:`close` when done. In ``"video"``
    mode (the default) MediaPipe tracks the face across frames, so timestamps
    must be strictly increasing.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        running_mode: RunningMode = "video",
    ) -> None:
        """Load the FaceLandmarker model.

        Args:
            model_path: Path to ``face_landmarker.task``.
            min_detection_confidence: Minimum face-detection score.
            min_presence_confidence: Minimum face-presence score.
            min_tracking_confidence: Minimum tracking score (video mode).
            running_mode: ``"video"`` for a frame stream, ``"image"`` for
                independent images.

        Raises:
            FileNotFoundError: If the model file is missing.
            ValueError: If ``running_mode`` is unknown.
        """
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"FaceLandmarker model not found at {model_path}; "
                "run scripts/download_models.py"
            )
        modes = {
            "video": vision.RunningMode.VIDEO,
            "image": vision.RunningMode.IMAGE,
        }
        if running_mode not in modes:
            raise ValueError(f"Unknown running_mode {running_mode!r}")

        # Pass the model as bytes: MediaPipe's path loader can fail on Windows
        # paths containing spaces or non-ASCII characters.
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_path.read_bytes()),
            running_mode=modes[running_mode],
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._running_mode = running_mode
        self._last_timestamp_ms: int | None = None

    @classmethod
    def from_config(
        cls, config: dict[str, Any], running_mode: RunningMode = "video"
    ) -> LandmarkExtractor:
        """Build an extractor from the ``landmarks`` section of the config."""
        return cls(
            resolve_path(require(config, "landmarks.model_path")),
            min_detection_confidence=require(
                config, "landmarks.min_detection_confidence"
            ),
            min_presence_confidence=require(
                config, "landmarks.min_presence_confidence"
            ),
            min_tracking_confidence=require(
                config, "landmarks.min_tracking_confidence"
            ),
            running_mode=running_mode,
        )

    def extract_frame(
        self, frame: np.ndarray, timestamp_ms: int, frame_index: int
    ) -> FrameLandmarks | None:
        """Detect the face in one BGR frame.

        Args:
            frame: ``HxWx3`` uint8 BGR image (OpenCV's native format).
            timestamp_ms: Frame timestamp; must increase strictly in video mode.
            frame_index: Zero-based index of the frame in its video.

        Returns:
            The frame's landmarks, or ``None`` if no face was detected.

        Raises:
            ValueError: If the frame is malformed or the timestamp does not
                increase in video mode.
        """
        validate_frame(frame)
        if self._running_mode == "video":
            if self._last_timestamp_ms is not None and (
                timestamp_ms <= self._last_timestamp_ms
            ):
                raise ValueError(
                    f"Timestamps must strictly increase in video mode: "
                    f"{timestamp_ms} <= {self._last_timestamp_ms}"
                )
            self._last_timestamp_ms = timestamp_ms

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._running_mode == "video":
            result = self._landmarker.detect_for_video(image, timestamp_ms)
        else:
            result = self._landmarker.detect(image)

        if not result.face_landmarks:
            return None
        return landmarks_to_frame(
            result.face_landmarks[0],
            result.facial_transformation_matrixes[0],
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            image_width=frame.shape[1],
            image_height=frame.shape[0],
        )

    def close(self) -> None:
        """Release the underlying MediaPipe graph."""
        self._landmarker.close()

    def __enter__(self) -> LandmarkExtractor:
        """Return self for use in a ``with`` block."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the extractor on leaving a ``with`` block."""
        self.close()
