"""Adapter for the UTA Real-Life Drowsiness Dataset (UTA-RLDD).

The official release is split into five folds of twelve subjects, each
shipped as two parts::

    Fold{k}_part{p}/<subject>/<level>.<mov|mp4|m4v>

where ``<level>`` is the dataset's own vigilance code: ``0`` alert, ``5``
low vigilance, ``10`` drowsy. These are class codes, not KSS scores. Each
video carries one label for its whole length, so window labels inherited
from it are weak labels.

This module turns the release into the pipeline's inputs:

- one session per video (session ID ``level{code}``), subject IDs prefixed
  ``uta-`` so they never collide with another dataset's;
- ``labels.csv``: the whole video labeled per :data:`LABEL_POLICY`
  (0 -> alert, 10 -> drowsy); low-vigilance videos get no interval, so
  their windows stay unlabeled and out of the binary task, but they are
  tagged ``vigilance=low`` for a separate evaluation;
- ``calibration.csv``: every session calibrates on the subject's alert
  video, whose first seconds are the enrollment slice;
- ``folds.json``: the official subject folds.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

SUBJECT_PREFIX = "uta-"
VIDEO_SUFFIXES: frozenset[str] = frozenset({".mov", ".mp4", ".m4v", ".avi"})
FOLD_PATTERN = re.compile(r"^Fold(?P<fold>\d+)(?:_part\d+)?$", re.IGNORECASE)
LEVELS: dict[int, str] = {0: "alert", 5: "low", 10: "drowsy"}
# Binary target per vigilance code; None = left unlabeled (not in the task).
LABEL_POLICY: dict[int, int | None] = {0: 0, 5: None, 10: 1}
ALERT_LEVEL = 0


@dataclass(frozen=True)
class Video:
    """One UTA-RLDD recording.

    Attributes:
        subject_id: Dataset-qualified subject, e.g. ``"uta-01"``.
        fold: Official fold number (1-5).
        level: Vigilance code: 0, 5 or 10.
        path: The video file.
    """

    subject_id: str
    fold: int
    level: int
    path: Path

    @property
    def session_id(self) -> str:
        """``level{code}``, unique per subject."""
        return f"level{self.level}"

    @property
    def label(self) -> int | None:
        """Binary target per :data:`LABEL_POLICY`."""
        return LABEL_POLICY[self.level]

    @property
    def vigilance(self) -> str:
        """``alert``, ``low`` or ``drowsy``."""
        return LEVELS[self.level]


def subject_key(folder_name: str) -> str:
    """Dataset-qualified subject ID for a subject folder (``"01"`` -> ``"uta-01"``)."""
    return f"{SUBJECT_PREFIX}{folder_name}"


def find_videos(root: Path, subjects: Iterable[str] | None = None) -> list[Video]:
    """Find every recording under the release root.

    Args:
        root: Folder holding the ``Fold*`` folders.
        subjects: Only keep these subject folders (e.g. ``["01", "02"]``,
            prefixed IDs also accepted), for a pilot run.

    Raises:
        FileNotFoundError: If no ``Fold*`` folder is found.
        ValueError: On a video whose name is not a vigilance code, a subject
            in two folds, or the same subject and level twice.
    """
    wanted = (
        None if subjects is None else {s.removeprefix(SUBJECT_PREFIX) for s in subjects}
    )
    folds = sorted(
        p for p in Path(root).iterdir() if p.is_dir() and FOLD_PATTERN.match(p.name)
    )
    if not folds:
        raise FileNotFoundError(f"No Fold* folders under {root}")

    videos: dict[tuple[str, int], Video] = {}
    subject_fold: dict[str, int] = {}
    for fold_dir in folds:
        fold = int(FOLD_PATTERN.match(fold_dir.name)["fold"])
        for subject_dir in sorted(p for p in fold_dir.iterdir() if p.is_dir()):
            if wanted is not None and subject_dir.name not in wanted:
                continue
            subject = subject_key(subject_dir.name)
            if subject_fold.setdefault(subject, fold) != fold:
                raise ValueError(
                    f"{subject} appears in fold {subject_fold[subject]} and {fold}"
                )
            for path in sorted(subject_dir.iterdir()):
                if path.suffix.lower() not in VIDEO_SUFFIXES:
                    continue
                if not path.stem.isdigit() or int(path.stem) not in LEVELS:
                    raise ValueError(
                        f"Unexpected video name {path}; expected 0, 5 or 10"
                    )
                level = int(path.stem)
                if (subject, level) in videos:
                    raise ValueError(f"Two level-{level} videos for {subject}: {path}")
                videos[(subject, level)] = Video(subject, fold, level, path)
    return [videos[k] for k in sorted(videos)]


def calibration_references(videos: Iterable[Video]) -> dict[tuple[str, str], str]:
    """Map each ``(subject, session)`` to the subject's alert session.

    Subjects without an alert video are left out (their sessions calibrate
    on their own first seconds).
    """
    videos = list(videos)
    alert = {v.subject_id: v.session_id for v in videos if v.level == ALERT_LEVEL}
    return {
        (v.subject_id, v.session_id): alert[v.subject_id]
        for v in videos
        if v.subject_id in alert
    }


def official_folds(videos: Iterable[Video]) -> dict[str, list[str]]:
    """``{"1": [subjects...], ...}``: the official subject folds."""
    folds: dict[str, set[str]] = {}
    for v in videos:
        folds.setdefault(str(v.fold), set()).add(v.subject_id)
    return {k: sorted(folds[k]) for k in sorted(folds, key=int)}
