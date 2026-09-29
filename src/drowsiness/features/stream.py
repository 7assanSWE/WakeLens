"""Per-frame feature streams and the missing-landmark (gap) policy.

Missing-landmark policy (``handle_gap``):

- A *gap* is a run of consecutive frames with no detected face.
- Gaps of at most ``max_gap_frames`` that follow a valid frame are filled by
  holding the last valid reading (brief detection dropouts, e.g. motion blur).
  Filled frames are marked ``held=True``.
- Longer gaps, and gaps at the start of a session (nothing to hold), are left
  as ``NaN``. Any gap longer than ``max_gap_frames`` sets the session-level
  ``low_confidence`` flag.

Downstream, ``NaN`` means "no measurement": :func:`eye_states` maps it to
``"no_face"``, which is distinct from ``"closed"``, and the temporal features
exclude it rather than counting it as either open or closed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from drowsiness.features.geometry import frame_features
from drowsiness.features.temporal import closure_duration
from drowsiness.landmarks.table import table_to_frames
from drowsiness.landmarks.video import frame_timestamp_ms

FEATURE_COLUMNS: tuple[str, ...] = (
    "ear_left",
    "ear_right",
    "ear",
    "mar",
    "yaw",
    "pitch",
    "roll",
)
EYE_STATES: tuple[str, ...] = ("open", "closed", "no_face")


@dataclass(frozen=True)
class GapReport:
    """Result of applying the gap policy to a feature stream.

    Attributes:
        stream: The stream with short gaps filled and a ``held`` column added.
        max_gap_frames: The policy's hold limit.
        gap_count: Number of gaps (runs of frames with no face).
        longest_gap_frames: Length of the longest gap (0 if none).
        held_frames: Frames filled by holding the last valid reading.
        low_confidence: True if any gap exceeded ``max_gap_frames``.
    """

    stream: pd.DataFrame
    max_gap_frames: int
    gap_count: int
    longest_gap_frames: int
    held_frames: int
    low_confidence: bool

    def summary(self) -> dict[str, int | bool]:
        """The report without the stream, as a JSON-ready dict."""
        return {
            "max_gap_frames": self.max_gap_frames,
            "gap_count": self.gap_count,
            "longest_gap_frames": self.longest_gap_frames,
            "held_frames": self.held_frames,
            "low_confidence": self.low_confidence,
        }


def build_feature_stream(
    landmark_table: pd.DataFrame, decoded_frames: int, fps: float
) -> pd.DataFrame:
    """Compute per-frame geometry for every decoded frame of a session.

    Frames absent from the landmark table (no face detected) are included with
    ``face_detected=False`` and ``NaN`` features, so the stream has exactly one
    row per decoded frame.

    Args:
        landmark_table: Phase 1 landmark table (detected frames only).
        decoded_frames: Total frames decoded from the video.
        fps: Frame rate used to derive timestamps.

    Returns:
        Columns ``frame_index``, ``timestamp_ms``, ``face_detected`` and
        :data:`FEATURE_COLUMNS`.

    Raises:
        ValueError: If frame indices are duplicated or out of range, or the
            table's timestamps disagree with ``fps``.
    """
    if decoded_frames <= 0:
        raise ValueError(f"decoded_frames must be positive, got {decoded_frames}")
    index = landmark_table["frame_index"].to_numpy()
    if len(np.unique(index)) != len(index):
        raise ValueError("Landmark table has duplicate frame indices")
    if len(index) and (index.min() < 0 or index.max() >= decoded_frames):
        raise ValueError(
            f"Frame indices must lie in [0, {decoded_frames}), "
            f"got [{index.min()}, {index.max()}]"
        )

    stream = pd.DataFrame({"frame_index": np.arange(decoded_frames)})
    stream["timestamp_ms"] = [frame_timestamp_ms(i, fps) for i in range(decoded_frames)]
    stream["face_detected"] = False
    for column in FEATURE_COLUMNS:
        stream[column] = np.nan

    for frame in table_to_frames(landmark_table):
        expected_ts = stream.at[frame.frame_index, "timestamp_ms"]
        if frame.timestamp_ms != expected_ts:
            raise ValueError(
                f"Frame {frame.frame_index} has timestamp {frame.timestamp_ms} ms "
                f"but {expected_ts} ms at {fps} fps; wrong fps?"
            )
        stream.loc[frame.frame_index, "face_detected"] = True
        for column, value in frame_features(frame).items():
            stream.at[frame.frame_index, column] = value
    return stream


def handle_gap(
    stream: pd.DataFrame,
    max_gap_frames: int,
    columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> GapReport:
    """Apply the missing-landmark policy described in the module docstring.

    Args:
        stream: Per-frame stream with a boolean ``face_detected`` column and
            feature ``columns`` (``NaN`` where no face was detected).
        max_gap_frames: Longest gap filled by holding the last valid reading.
        columns: Feature columns to fill.

    Returns:
        A :class:`GapReport`; the input stream is not modified.

    Raises:
        ValueError: If ``max_gap_frames`` is negative.
    """
    if max_gap_frames < 0:
        raise ValueError(f"max_gap_frames must be >= 0, got {max_gap_frames}")
    out = stream.copy()
    out["held"] = False
    detected = out["face_detected"].to_numpy(dtype=bool)

    gaps: list[tuple[int, int]] = []
    i = 0
    while i < len(detected):
        if detected[i]:
            i += 1
            continue
        start = i
        while i < len(detected) and not detected[i]:
            i += 1
        gaps.append((start, i))

    held = 0
    for start, stop in gaps:
        if start > 0 and stop - start <= max_gap_frames:
            fill_rows = out.index[start:stop]
            source_row = out.index[start - 1]
            for column in columns:
                out.loc[fill_rows, column] = out.at[source_row, column]
            out.loc[fill_rows, "held"] = True
            held += stop - start

    longest = max((stop - start for start, stop in gaps), default=0)
    return GapReport(
        stream=out,
        max_gap_frames=max_gap_frames,
        gap_count=len(gaps),
        longest_gap_frames=longest,
        held_frames=held,
        low_confidence=longest > max_gap_frames,
    )


def eye_states(ear: np.ndarray, closed_threshold: float) -> pd.Categorical:
    """Classify each frame as ``"open"``, ``"closed"`` or ``"no_face"``.

    Args:
        ear: Per-frame EAR after the gap policy (``NaN`` = no measurement).
        closed_threshold: EAR below this counts as closed.
    """
    ear = np.asarray(ear, dtype=np.float64)
    states = np.where(
        np.isnan(ear), "no_face", np.where(ear < closed_threshold, "closed", "open")
    )
    return pd.Categorical(states, categories=list(EYE_STATES))


def compute_frame_features(
    landmark_table: pd.DataFrame,
    *,
    decoded_frames: int,
    fps: float,
    max_gap_frames: int,
    closed_threshold: float,
) -> GapReport:
    """Full per-frame feature pipeline for one session.

    Builds the stream, applies the gap policy, then adds ``eye_state`` and
    the running ``closure_duration_s``.

    Returns:
        A :class:`GapReport` whose ``stream`` is the per-frame feature table.
    """
    stream = build_feature_stream(landmark_table, decoded_frames, fps)
    report = handle_gap(stream, max_gap_frames)
    ear = report.stream["ear"].to_numpy()
    report.stream["eye_state"] = eye_states(ear, closed_threshold)
    report.stream["closure_duration_s"] = closure_duration(
        ear, report.stream["timestamp_ms"].to_numpy(), closed_threshold
    )
    return report
