"""Adapter for the NTHU-DDD frame archive (Kaggle "Multi class" release).

The archive holds JPEG frames, not videos, named::

    {subject}_{scenario}_{behavior}_{frame}_{drowsy|notdrowsy}.jpg

e.g. ``001_glasses_sleepyCombination_42_drowsy.jpg``, spread over
``drowsy/<behavior>/`` and ``notdrowsy/`` folders. Each (subject, scenario,
behavior) is one recording with contiguous frame numbers from 0, so it is
rebuilt as an ordered frame sequence. Labels are per frame.

This module turns the archive into the pipeline's inputs:

- one ordered frame list per session (session ID ``{scenario}_{behavior}``);
- ``labels.csv`` intervals from the per-frame labels;
- ``sessions.csv`` with condition tags (``lighting``, ``glasses``);
- ``calibration.csv`` pointing every session at the same subject and
  scenario's ``nonsleepyCombination`` recording (all alert), whose first
  seconds serve as the driver's calibration.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from drowsiness.landmarks.video import frame_timestamp_ms

FRAME_PATTERN = re.compile(
    r"^(?P<subject>\d+)_(?P<scenario>.+)_"
    r"(?P<behavior>nonsleepyCombination|sleepyCombination|slowBlinkWithNodding|yawning)_"
    r"(?P<frame>\d+)_(?P<label>drowsy|notdrowsy)\.jpg$"
)
ALERT_BEHAVIOR = "nonsleepyCombination"


@dataclass(frozen=True)
class Sequence:
    """One reconstructed recording.

    Attributes:
        subject_id: e.g. ``"001"``.
        scenario: e.g. ``"glasses"``, ``"noglasses"``, ``"night_noglasses"``.
        behavior: e.g. ``"yawning"``.
        frames: Frame image paths ordered by frame number (0, 1, 2, ...).
        labels: Per-frame label, 1 drowsy / 0 not drowsy, aligned with frames.
    """

    subject_id: str
    scenario: str
    behavior: str
    frames: tuple[Path, ...]
    labels: tuple[int, ...]

    @property
    def session_id(self) -> str:
        """``{scenario}_{behavior}``, unique per subject."""
        return f"{self.scenario}_{self.behavior}"

    @property
    def lighting(self) -> str:
        """``night`` for NTHU-DDD ``night_*`` scenarios, else ``day``."""
        return "night" if self.scenario.startswith("night") else "day"

    @property
    def glasses(self) -> str:
        """Eyewear condition from the scenario name."""
        name = self.scenario.removeprefix("night_")
        return {"glasses": "yes", "noglasses": "no", "sunglasses": "sunglasses"}.get(
            name, name
        )


def parse_frame_name(name: str) -> dict[str, str | int] | None:
    """Parse one frame file name; None if it does not match the pattern."""
    match = FRAME_PATTERN.match(name)
    if match is None:
        return None
    parts = match.groupdict()
    return {
        "subject_id": parts["subject"],
        "scenario": parts["scenario"],
        "behavior": parts["behavior"],
        "frame": int(parts["frame"]),
        "label": 1 if parts["label"] == "drowsy" else 0,
    }


def collect_sequences(paths: Iterable[Path]) -> list[Sequence]:
    """Group frame files into ordered sequences.

    Raises:
        ValueError: On a file name that does not match, a duplicated frame, or
            a sequence whose frame numbers are not contiguous from 0.
    """
    grouped: dict[tuple[str, str, str], dict[int, tuple[Path, int]]] = {}
    for path in paths:
        parsed = parse_frame_name(path.name)
        if parsed is None:
            raise ValueError(f"Unrecognized NTHU-DDD frame name: {path.name}")
        key = (parsed["subject_id"], parsed["scenario"], parsed["behavior"])
        frames = grouped.setdefault(key, {})
        if parsed["frame"] in frames:
            raise ValueError(f"Duplicate frame {parsed['frame']} in {key}")
        frames[parsed["frame"]] = (path, parsed["label"])

    sequences = []
    for (subject, scenario, behavior), frames in sorted(grouped.items()):
        numbers = sorted(frames)
        if numbers != list(range(len(numbers))):
            missing = sorted(set(range(numbers[-1] + 1)) - set(numbers))[:5]
            raise ValueError(
                f"{subject}/{scenario}_{behavior}: frames not contiguous from 0 "
                f"(missing e.g. {missing})"
            )
        sequences.append(
            Sequence(
                subject_id=subject,
                scenario=scenario,
                behavior=behavior,
                frames=tuple(frames[n][0] for n in numbers),
                labels=tuple(frames[n][1] for n in numbers),
            )
        )
    return sequences


def label_intervals(labels: Iterable[int], fps: float) -> list[tuple[int, int, int]]:
    """Per-frame labels to ``(start_ms, end_ms, label)`` runs at Phase 1 timestamps."""
    intervals: list[tuple[int, int, int]] = []
    labels = list(labels)
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            intervals.append(
                (
                    frame_timestamp_ms(start, fps),
                    frame_timestamp_ms(i, fps),
                    labels[start],
                )
            )
            start = i
    return intervals


def calibration_references(sequences: Iterable[Sequence]) -> dict[tuple[str, str], str]:
    """Map each ``(subject, session)`` to its calibration session.

    The reference is the same subject and scenario's ``nonsleepyCombination``
    session. Sessions without one are left out (they calibrate on their own
    first seconds).
    """
    sequences = list(sequences)
    alert = {
        (s.subject_id, s.scenario): s.session_id
        for s in sequences
        if s.behavior == ALERT_BEHAVIOR
    }
    return {
        (s.subject_id, s.session_id): alert[(s.subject_id, s.scenario)]
        for s in sequences
        if (s.subject_id, s.scenario) in alert
    }
