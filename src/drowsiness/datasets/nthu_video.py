"""Adapter for the original NTHU-DDD video release (licensed from NTHU CV Lab).

Unlike the Kaggle frame archive (:mod:`drowsiness.datasets.nthu_ddd`), the
original release keeps real video timing: day recordings run at 30 fps and
night recordings at 15 fps, so timestamps come from the container (or a
per-scenario override), never from an assumed rate. The layout is::

    <root>/<partition>/<subject>/<scenario>/<behavior>.<avi|mp4>
    <root>/<partition>/<subject>/<scenario>/<subject>_<behavior>_drowsiness.txt

where the label file is one ``0``/``1`` character per frame (1 = drowsy).
A folder whose path contains ``Evaluation`` holds the official evaluation
subjects; they are tagged ``partition=eval`` and kept out of model
selection.

Subject IDs are prefixed ``nthuv-`` so they are never mistaken for the
Kaggle subset's (same people, not independent data) or another dataset's.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from drowsiness.datasets.nthu_ddd import ALERT_BEHAVIOR

SUBJECT_PREFIX = "nthuv-"
VIDEO_SUFFIXES: frozenset[str] = frozenset({".avi", ".mp4", ".mov"})
LABEL_SUFFIX = "_drowsiness.txt"


@dataclass(frozen=True)
class Recording:
    """One original NTHU-DDD video and its label file.

    Attributes:
        subject_id: Dataset-qualified subject, e.g. ``"nthuv-001"``.
        scenario: e.g. ``"glasses"``, ``"night_noglasses"``.
        behavior: e.g. ``"yawning"``.
        partition: ``"train"`` or ``"eval"``.
        video: The video file.
        label_file: The per-frame label string, or None if absent.
    """

    subject_id: str
    scenario: str
    behavior: str
    partition: str
    video: Path
    label_file: Path | None

    @property
    def session_id(self) -> str:
        """``{scenario}_{behavior}``, unique per subject."""
        return f"{self.scenario}_{self.behavior}"

    @property
    def lighting(self) -> str:
        """``night`` for ``night_*`` scenarios, else ``day``."""
        return "night" if self.scenario.startswith("night") else "day"

    @property
    def glasses(self) -> str:
        """Eyewear condition from the scenario name."""
        name = self.scenario.removeprefix("night_")
        return {"glasses": "yes", "noglasses": "no", "sunglasses": "sunglasses"}.get(
            name, name
        )


def _label_file(video: Path, subject: str) -> Path | None:
    candidates = [
        video.with_name(f"{subject}_{video.stem}{LABEL_SUFFIX}"),
        video.with_name(f"{video.stem}{LABEL_SUFFIX}"),
    ]
    return next((p for p in candidates if p.is_file()), None)


def find_recordings(
    root: Path, subjects: Iterable[str] | None = None
) -> list[Recording]:
    """Find every ``<subject>/<scenario>/<behavior>`` video under ``root``.

    Args:
        root: The release root (searched recursively).
        subjects: Only keep these subject folders (``"001"`` or
            ``"nthuv-001"``), for a pilot run.

    Raises:
        FileNotFoundError: If no video is found.
        ValueError: If one subject appears in both partitions, or a session
            appears twice.
    """
    wanted = (
        None if subjects is None else {s.removeprefix(SUBJECT_PREFIX) for s in subjects}
    )
    found: dict[tuple[str, str], Recording] = {}
    partitions: dict[str, str] = {}
    for video in sorted(Path(root).rglob("*")):
        if video.suffix.lower() not in VIDEO_SUFFIXES or not video.is_file():
            continue
        scenario_dir = video.parent
        subject = scenario_dir.parent.name
        if wanted is not None and subject not in wanted:
            continue
        partition = (
            "eval"
            if any("evaluation" in p.lower() for p in video.relative_to(root).parts)
            else "train"
        )
        recording = Recording(
            subject_id=f"{SUBJECT_PREFIX}{subject}",
            scenario=scenario_dir.name,
            behavior=video.stem,
            partition=partition,
            video=video,
            label_file=_label_file(video, subject),
        )
        key = (recording.subject_id, recording.session_id)
        if key in found:
            raise ValueError(f"Session {key} found twice: {found[key].video}, {video}")
        if partitions.setdefault(recording.subject_id, partition) != partition:
            raise ValueError(f"{recording.subject_id} is in both partitions")
        found[key] = recording
    if not found:
        raise FileNotFoundError(f"No NTHU-DDD videos under {root}")
    return [found[k] for k in sorted(found)]


def read_frame_labels(path: Path) -> list[int]:
    """Parse a label file: one ``0``/``1`` character per frame.

    Raises:
        ValueError: On any other character, or an empty file.
    """
    text = "".join(Path(path).read_text(encoding="utf-8").split())
    if not text:
        raise ValueError(f"{path} holds no labels")
    bad = set(text) - {"0", "1"}
    if bad:
        raise ValueError(f"{path}: labels must be 0 or 1, found {sorted(bad)}")
    return [int(c) for c in text]


def align_labels(labels: list[int], frames: int, tolerance: int) -> list[int]:
    """Check the label count against the video's frame count.

    Up to ``tolerance`` trailing frames may differ (containers often report
    a frame more or less): extra labels are dropped; missing ones are left
    off, so those frames stay unlabeled.

    Raises:
        ValueError: If the counts differ by more than ``tolerance``.
    """
    if abs(len(labels) - frames) > tolerance:
        raise ValueError(
            f"{len(labels)} labels for {frames} video frames "
            f"(tolerance {tolerance}): labels and video are misaligned"
        )
    return labels[:frames]


def calibration_references(
    recordings: Iterable[Recording],
) -> dict[tuple[str, str], str]:
    """Map each session to the same subject and scenario's all-alert recording."""
    recordings = list(recordings)
    alert = {
        (r.subject_id, r.scenario): r.session_id
        for r in recordings
        if r.behavior == ALERT_BEHAVIOR
    }
    return {
        (r.subject_id, r.session_id): alert[(r.subject_id, r.scenario)]
        for r in recordings
        if (r.subject_id, r.scenario) in alert
    }
