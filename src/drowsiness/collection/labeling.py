"""Labeling recorded sessions: manual marks, interval building, CSV upserts."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from drowsiness.landmarks.video import frame_timestamp_ms
from drowsiness.windowing.labels import LABEL_COLUMNS, SESSION_KEY


def parse_conditions(items: Sequence[str]) -> dict[str, str]:
    """``["lighting=day", "glasses=no"]`` -> ``{"lighting": "day", "glasses": "no"}``.

    Raises:
        ValueError: On an item without ``=`` or a repeated key.
    """
    conditions: dict[str, str] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key or not value:
            raise ValueError(f"Condition must look like key=value, got {item!r}")
        if key in conditions:
            raise ValueError(f"Condition {key!r} given twice")
        conditions[key] = value
    return conditions


def intervals_from_marks(
    marks: Iterable[tuple[int, int | None]], n_frames: int, fps: float
) -> list[tuple[int, int, int]]:
    """Turn "from this frame on, the label is X" marks into label intervals.

    Args:
        marks: ``(frame_index, label)`` pairs; ``label`` is 0, 1, or None
            (unlabeled from here). A later mark at the same frame wins.
            Frames before the first mark are unlabeled.
        n_frames: Frames in the video.
        fps: Video frame rate.

    Returns:
        ``(start_ms, end_ms, label)`` for every labeled run, at the frame
        timestamps Phase 1 assigns; adjacent marks with the same label merge.

    Raises:
        ValueError: On a frame index outside the video or an invalid label.
    """
    by_frame: dict[int, int | None] = {}
    for frame, label in marks:
        if not 0 <= frame < n_frames:
            raise ValueError(f"Mark at frame {frame} is outside [0, {n_frames})")
        if label not in (0, 1, None):
            raise ValueError(f"Label must be 0, 1 or None, got {label!r}")
        by_frame[frame] = label

    intervals: list[tuple[int, int, int]] = []
    boundaries = sorted(by_frame)
    for i, start in enumerate(boundaries):
        stop = boundaries[i + 1] if i + 1 < len(boundaries) else n_frames
        label = by_frame[start]
        if label is None:
            continue
        start_ms, end_ms = frame_timestamp_ms(start, fps), frame_timestamp_ms(stop, fps)
        if intervals and intervals[-1][2] == label and intervals[-1][1] == start_ms:
            intervals[-1] = (intervals[-1][0], end_ms, label)
        else:
            intervals.append((start_ms, end_ms, label))
    return intervals


def upsert_session_rows(
    path: str | Path, rows: Sequence[dict[str, Any]], sort_by: Sequence[str] = ()
) -> int:
    """Replace every row of the sessions in ``rows`` in a CSV, then write it.

    Rows are keyed by ``(subject_id, session_id)``: all existing rows for a
    session present in ``rows`` are dropped before the new ones are added, so
    re-labeling a session never duplicates it. IDs are kept as strings.

    Returns:
        How many existing rows were replaced.

    Raises:
        ValueError: If ``rows`` is empty or lacks the key columns.
    """
    if not rows:
        raise ValueError("No rows to write")
    new = pd.DataFrame(list(rows))
    missing = [k for k in SESSION_KEY if k not in new.columns]
    if missing:
        raise ValueError(f"Rows lack key columns: {missing}")
    new = new.astype({k: str for k in SESSION_KEY})
    path = Path(path)
    if path.is_file():
        old = pd.read_csv(path, dtype={k: str for k in SESSION_KEY})
        keys = set(new[list(SESSION_KEY)].itertuples(index=False, name=None))
        stale = old[list(SESSION_KEY)].apply(tuple, axis=1).isin(keys)
        replaced = int(stale.sum())
        table = pd.concat([old[~stale], new], ignore_index=True)
    else:
        replaced = 0
        table = new
    table = table.sort_values([*SESSION_KEY, *sort_by], kind="stable")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return replaced


def label_table_rows(
    subject_id: str, session_id: str, intervals: Iterable[tuple[int, int, int]]
) -> list[dict[str, Any]]:
    """``labels.csv`` rows (see ``LABEL_COLUMNS``) for one session's intervals."""
    return [
        dict(zip(LABEL_COLUMNS, (subject_id, session_id, s, e, lab), strict=True))
        for s, e, lab in intervals
    ]


class ManualLabeler:
    """Keyboard state machine for reviewing a video and marking labels.

    Keys: ``0`` alert from here, ``1`` drowsy from here, ``u`` unlabeled
    from here, space play/pause, ``a``/``d`` one frame back/forward, ``j``/``l``
    five seconds back/forward, ``s`` save, ``q`` quit without saving.
    """

    def __init__(self, n_frames: int, fps: float) -> None:
        """Start paused at frame 0 with no marks."""
        if n_frames <= 0:
            raise ValueError("Video has no frames")
        self.n_frames, self.fps = n_frames, fps
        self.position = 0
        self.playing = False
        self.marks: dict[int, int | None] = {}

    def _seek(self, frame: int) -> None:
        self.position = min(max(frame, 0), self.n_frames - 1)

    def label_at(self, frame: int) -> int | None:
        """The label in effect at ``frame`` (None if unlabeled)."""
        earlier = [f for f in self.marks if f <= frame]
        return self.marks[max(earlier)] if earlier else None

    def handle(self, key: str | None) -> str | None:
        """Apply one key press; return ``"save"`` or ``"quit"`` when done."""
        jump = round(5 * self.fps)
        if key in ("0", "1"):
            self.marks[self.position] = int(key)
        elif key == "u":
            self.marks[self.position] = None
        elif key == " ":
            self.playing = not self.playing
        elif key in ("a", "d", "j", "l"):
            self.playing = False
            step = {"a": -1, "d": 1, "j": -jump, "l": jump}[key]
            self._seek(self.position + step)
        elif key == "s":
            return "save"
        elif key == "q":
            return "quit"
        return None

    def tick(self) -> None:
        """Advance one frame while playing; pause at the last frame."""
        if self.playing:
            if self.position >= self.n_frames - 1:
                self.playing = False
            else:
                self.position += 1

    def intervals(self) -> list[tuple[int, int, int]]:
        """The marked labels as ``(start_ms, end_ms, label)`` intervals."""
        return intervals_from_marks(self.marks.items(), self.n_frames, self.fps)
