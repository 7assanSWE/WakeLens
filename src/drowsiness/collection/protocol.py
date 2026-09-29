"""Scripted recording protocols: timed, labeled segments with on-screen prompts.

Segment boundaries are converted to frame indices at the recording's fps, so
labels derived from them line up exactly with the frames Phase 1 extracts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from drowsiness.landmarks.video import frame_timestamp_ms


@dataclass(frozen=True)
class Segment:
    """One protocol step.

    Attributes:
        name: Short identifier, e.g. ``"slow_blinks"``.
        label: 0 alert, 1 drowsy.
        duration_s: Length in seconds.
        prompt: Instruction shown to the subject.
    """

    name: str
    label: int
    duration_s: float
    prompt: str


@dataclass(frozen=True)
class Protocol:
    """A named sequence of segments; the first is the calibration."""

    name: str
    segments: tuple[Segment, ...]

    @property
    def duration_s(self) -> float:
        """Total length of all segments."""
        return sum(s.duration_s for s in self.segments)


@dataclass(frozen=True)
class ScheduledSegment:
    """A segment placed on the frame timeline: frames ``[start, stop)``."""

    segment: Segment
    start_frame: int
    stop_frame: int


def load_protocol(path: str | Path, calibration_s: float) -> Protocol:
    """Load and validate a protocol YAML file.

    Args:
        path: Protocol file.
        calibration_s: ``calibration.duration_s``; the first segment must be a
            label-0 segment named ``calibration`` of exactly this length.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: On a malformed protocol.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Protocol not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "name" not in raw or not raw.get("segments"):
        raise ValueError(f"{path}: needs a name and a non-empty segments list")

    segments = []
    for i, item in enumerate(raw["segments"]):
        missing = [
            k for k in ("name", "label", "duration_s", "prompt") if k not in item
        ]
        if missing:
            raise ValueError(f"{path}: segment {i} is missing {missing}")
        if item["label"] not in (0, 1):
            raise ValueError(f"{path}: segment {item['name']!r} label must be 0 or 1")
        if item["duration_s"] <= 0:
            raise ValueError(f"{path}: segment {item['name']!r} needs duration_s > 0")
        segments.append(
            Segment(
                str(item["name"]),
                int(item["label"]),
                float(item["duration_s"]),
                str(item["prompt"]),
            )
        )

    first = segments[0]
    if first.name != "calibration" or first.label != 0:
        raise ValueError(f"{path}: first segment must be 'calibration' with label 0")
    if first.duration_s != calibration_s:
        raise ValueError(
            f"{path}: calibration segment is {first.duration_s} s but "
            f"calibration.duration_s is {calibration_s} s"
        )
    names = [s.name for s in segments]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: segment names must be unique")
    return Protocol(str(raw["name"]), tuple(segments))


def schedule(protocol: Protocol, fps: float) -> list[ScheduledSegment]:
    """Place segments on the frame timeline at ``fps``.

    Boundaries are ``round(cumulative_seconds * fps)``, so segments tile the
    timeline with no gaps or overlaps and the calibration segment ends exactly
    where :class:`LiveCalibrator` stops collecting.
    """
    scheduled = []
    elapsed = 0.0
    for segment in protocol.segments:
        start = round(elapsed * fps)
        elapsed += segment.duration_s
        scheduled.append(ScheduledSegment(segment, start, round(elapsed * fps)))
    return scheduled


def label_rows(
    subject_id: str,
    session_id: str,
    segments: list[dict[str, object]],
    fps: float,
) -> list[dict[str, object]]:
    """``labels.csv`` rows for recorded segments.

    Args:
        subject_id: Subject ID.
        session_id: Session ID.
        segments: Recorded segments with ``label``, ``start_frame`` and
            ``stop_frame`` (as stored in the session metadata).
        fps: The video's frame rate.

    Returns:
        One row per non-empty segment, with ``start_ms``/``end_ms`` at the
        same frame timestamps Phase 1 assigns.
    """
    rows = []
    for s in segments:
        start, stop = int(s["start_frame"]), int(s["stop_frame"])
        if stop <= start:
            continue
        rows.append(
            {
                "subject_id": subject_id,
                "session_id": session_id,
                "start_ms": frame_timestamp_ms(start, fps),
                "end_ms": frame_timestamp_ms(stop, fps),
                "label": int(s["label"]),
            }
        )
    return rows
