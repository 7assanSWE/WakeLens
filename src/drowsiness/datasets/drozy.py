"""Adapter for DROZY, the ULg Multimodality Drowsiness Database.

DROZY (Massoz et al., WACV 2016) films 14 people with a near-infrared camera
during three 10-minute psychomotor vigilance tests: test 1 rested with the
room lights on, tests 2 and 3 after about 21 and 28 hours awake with the
room lights off. Before each test the subject rated their sleepiness on the
Karolinska Sleepiness Scale (KSS, 1-9). Some tests are missing (7-1 never
happened; 9-1, 10-2, 12-2, 12-3 and 13-3 were lost).

This module turns the archive into the pipeline's inputs:

- one session per test video ``videos_i8/<subject>-<test>.mp4``, session ID
  ``test<test>``, subject ID zero-padded (``"01"`` .. ``"14"``);
- ``lighting``: ``day`` for test 1 (lights on), ``night`` for tests 2-3
  (lights off);
- a whole-session label from the KSS rating: drowsy when the rating is at
  least the configured threshold (7, "sleepy" on the scale), else alert;
- calibration on the same subject's test 1 (rested, all alert), as NTHU-DDD
  sessions calibrate on the subject's all-alert recording. Subjects without
  a test 1 calibrate on each session's own first seconds.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

VIDEO_PATTERN = re.compile(r"^DROZY/videos_i8/(?P<subject>\d+)-(?P<test>[123])\.mp4$")
REFERENCE_TEST = 1


@dataclass(frozen=True)
class DrozySession:
    """One DROZY test.

    Attributes:
        subject_id: Zero-padded subject number, e.g. ``"03"``.
        test: Test number 1-3.
        kss: The subject's KSS rating before the test.
        member: Path of the video inside the archive.
    """

    subject_id: str
    test: int
    kss: int
    member: str

    @property
    def session_id(self) -> str:
        """``test<n>``, unique per subject."""
        return f"test{self.test}"

    @property
    def lighting(self) -> str:
        """``day`` (lights on) for test 1, ``night`` (lights off) for tests 2-3."""
        return "day" if self.test == 1 else "night"

    def label(self, drowsy_at_least: int) -> int:
        """1 (drowsy) if the KSS rating is at least ``drowsy_at_least``, else 0."""
        return int(self.kss >= drowsy_at_least)


def parse_kss(text: str) -> dict[tuple[str, int], int]:
    """Parse ``KSS.txt``: one line per subject (1..14), one column per test.

    A rating of 0 marks a test without a recorded value (test 7-1) and is
    left out.

    Raises:
        ValueError: On a malformed line or a rating outside 0-9.
    """
    ratings: dict[tuple[str, int], int] = {}
    lines = [line for line in text.splitlines() if line.strip()]
    for number, line in enumerate(lines, start=1):
        values = line.split()
        if len(values) != 3 or not all(v.isdigit() for v in values):
            raise ValueError(f"KSS.txt line {number}: expected 3 ratings, got {line!r}")
        for test, value in enumerate(values, start=1):
            kss = int(value)
            if not 0 <= kss <= 9:
                raise ValueError(f"KSS.txt line {number}: rating {kss} out of range")
            if kss:
                ratings[(f"{number:02d}", test)] = kss
    return ratings


def find_sessions(
    members: Iterable[str], kss: dict[tuple[str, int], int]
) -> tuple[list[DrozySession], list[str]]:
    """Pair every test video in the archive with its KSS rating.

    Returns:
        Sessions sorted by subject and test, and problems: videos without a
        KSS rating (never silently dropped).
    """
    sessions, problems = [], []
    for member in members:
        match = VIDEO_PATTERN.match(member)
        if match is None:
            continue
        subject, test = f"{int(match['subject']):02d}", int(match["test"])
        if (subject, test) not in kss:
            problems.append(f"no KSS rating for {member}")
            continue
        sessions.append(DrozySession(subject, test, kss[(subject, test)], member))
    return sorted(sessions, key=lambda s: (s.subject_id, s.test)), problems


def calibration_references(
    sessions: Iterable[DrozySession],
) -> dict[tuple[str, str], str]:
    """Map each ``(subject, session)`` to the subject's test 1, when it exists."""
    sessions = list(sessions)
    rested = {s.subject_id for s in sessions if s.test == REFERENCE_TEST}
    return {
        (s.subject_id, s.session_id): f"test{REFERENCE_TEST}"
        for s in sessions
        if s.subject_id in rested
    }
