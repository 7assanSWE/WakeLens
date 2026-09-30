"""Subject-independent train/val/test splitting.

Every subject is assigned to exactly one split, so no person's windows are
seen in training and then scored in validation or test. The assignment is a
split-to-subjects mapping (the same shape as the JSON file on disk) so that
a corrupted assignment - one subject in two splits - is representable and
caught by :func:`assert_no_leakage` rather than silently deduplicated.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from drowsiness.config import require, resolve_path

logger = logging.getLogger(__name__)

SPLITS: tuple[str, ...] = ("train", "val", "test")


class LeakageError(RuntimeError):
    """Raised when a subject's data could reach more than one split."""


class SplitMismatchError(ValueError):
    """Raised when a frozen split file no longer matches the config or data."""


@dataclass(frozen=True)
class SplitAssignment:
    """Which subjects belong to which split.

    Attributes:
        dataset: Dataset the split was made for.
        seed: Random seed used for the shuffle.
        ratios: Target fraction of subjects per split.
        splits: Subjects per split, e.g. ``{"train": ("001", ...), ...}``.
    """

    dataset: str
    seed: int
    ratios: dict[str, float]
    splits: dict[str, tuple[str, ...]]

    def subjects(self, split: str) -> tuple[str, ...]:
        """Subjects assigned to ``split``."""
        if split not in SPLITS:
            raise KeyError(f"Unknown split {split!r}; expected one of {SPLITS}")
        return self.splits.get(split, ())

    def all_subjects(self) -> set[str]:
        """Every subject appearing in any split."""
        return {s for subjects in self.splits.values() for s in subjects}


def _validate_ratios(ratios: Mapping[str, float]) -> dict[str, float]:
    if set(ratios) != set(SPLITS):
        raise ValueError(f"Ratios must have keys {SPLITS}, got {sorted(ratios)}")
    if any(r < 0 for r in ratios.values()):
        raise ValueError(f"Ratios must be non-negative, got {dict(ratios)}")
    if not np.isclose(sum(ratios.values()), 1.0):
        raise ValueError(f"Ratios must sum to 1, got {sum(ratios.values())}")
    return {split: float(ratios[split]) for split in SPLITS}


def split_sizes(n_subjects: int, ratios: Mapping[str, float]) -> dict[str, int]:
    """How many subjects each split gets.

    Largest-remainder rounding of ``ratio * n_subjects`` (ties broken in
    train/val/test order), then every split with a positive ratio is
    guaranteed at least one subject by taking from the largest split.

    Raises:
        ValueError: On invalid ratios, or fewer subjects than splits with a
            positive ratio.
    """
    ratios = _validate_ratios(ratios)
    needed = sum(1 for r in ratios.values() if r > 0)
    if n_subjects < needed:
        raise ValueError(
            f"Need at least {needed} subjects for a subject-independent split, "
            f"got {n_subjects}"
        )
    exact = {split: ratios[split] * n_subjects for split in SPLITS}
    sizes = {split: int(np.floor(exact[split])) for split in SPLITS}
    by_remainder = sorted(
        SPLITS, key=lambda s: (-(exact[s] - sizes[s]), SPLITS.index(s))
    )
    for split in by_remainder[: n_subjects - sum(sizes.values())]:
        sizes[split] += 1
    for split in SPLITS:
        if ratios[split] > 0 and sizes[split] == 0:
            donor = max(SPLITS, key=lambda s: (sizes[s], -SPLITS.index(s)))
            sizes[donor] -= 1
            sizes[split] += 1
    return sizes


def subject_independent_split(
    subject_ids: Iterable[str],
    ratios: Mapping[str, float],
    seed: int,
    dataset: str = "",
) -> SplitAssignment:
    """Randomly assign each subject to exactly one of train/val/test.

    The result depends only on the *set* of subjects and the seed: IDs are
    de-duplicated and sorted before a seeded shuffle, so input order and
    repeated IDs (e.g. one per window) do not matter.

    Args:
        subject_ids: Subject IDs, possibly repeated.
        ratios: Fraction of subjects per split; keys ``train``, ``val``,
            ``test``; must sum to 1.
        seed: Seed for the shuffle.
        dataset: Dataset name recorded in the assignment.

    Raises:
        ValueError: On invalid ratios or too few subjects.
    """
    subjects = sorted({str(s) for s in subject_ids})
    sizes = split_sizes(len(subjects), ratios)
    order = np.random.default_rng(seed).permutation(len(subjects))
    shuffled = [subjects[i] for i in order]

    splits: dict[str, tuple[str, ...]] = {}
    start = 0
    for split in SPLITS:
        splits[split] = tuple(sorted(shuffled[start : start + sizes[split]]))
        start += sizes[split]
    return SplitAssignment(
        dataset=dataset,
        seed=seed,
        ratios=_validate_ratios(ratios),
        splits=splits,
    )


def subject_to_splits(assignment: SplitAssignment) -> dict[str, list[str]]:
    """Map each subject to every split it is listed in (normally exactly one)."""
    mapping: dict[str, list[str]] = {}
    for split in SPLITS:
        for subject in assignment.subjects(split):
            mapping.setdefault(subject, []).append(split)
    return mapping


def assert_no_leakage(
    windows_df: pd.DataFrame, split_assignment: SplitAssignment
) -> None:
    """Hard check that no subject's windows can reach more than one split.

    Call before any training or evaluation. Checks that:

    1. no subject is listed in more than one split of the assignment;
    2. every subject in ``windows_df`` is assigned to a split;
    3. if ``windows_df`` has a ``split`` column, every window's split matches
       its subject's assigned split (so no subject spans splits).

    Raises:
        LeakageError: Describing every violation found.
    """
    problems = []
    mapping = subject_to_splits(split_assignment)

    multi = {s: splits for s, splits in mapping.items() if len(splits) > 1}
    if multi:
        problems.append(f"subjects in more than one split: {multi}")

    subjects = set(windows_df["subject_id"].astype(str))
    unassigned = sorted(subjects - set(mapping))
    if unassigned:
        problems.append(f"subjects with no assigned split: {unassigned}")

    if "split" in windows_df.columns:
        per_subject = windows_df.groupby(windows_df["subject_id"].astype(str))[
            "split"
        ].unique()
        for subject, splits in per_subject.items():
            if len(splits) > 1:
                problems.append(f"subject {subject} has windows in {sorted(splits)}")
            elif subject in mapping and splits[0] not in mapping[subject]:
                problems.append(
                    f"subject {subject} windows marked {splits[0]!r} "
                    f"but assigned to {mapping[subject]}"
                )

    if problems:
        raise LeakageError("Subject leakage detected: " + "; ".join(problems))


def assign_splits(
    windows_df: pd.DataFrame, split_assignment: SplitAssignment
) -> pd.DataFrame:
    """Return a copy of ``windows_df`` with a ``split`` column from the assignment.

    Raises:
        LeakageError: If the assignment or the result fails
            :func:`assert_no_leakage`.
    """
    assert_no_leakage(windows_df, split_assignment)
    mapping = subject_to_splits(split_assignment)
    out = windows_df.copy()
    out["split"] = out["subject_id"].astype(str).map(lambda s: mapping[s][0])
    assert_no_leakage(out, split_assignment)
    return out


def split_path(config: dict[str, Any], dataset: str) -> Path:
    """``<paths.splits_dir>/<dataset>_split.json``."""
    return resolve_path(require(config, "paths.splits_dir")) / f"{dataset}_split.json"


def save_split(assignment: SplitAssignment, path: str | Path) -> Path:
    """Write an assignment to JSON. Never overwrites an existing split file.

    Raises:
        FileExistsError: If ``path`` already exists.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen split file {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": assignment.dataset,
        "seed": assignment.seed,
        "ratios": assignment.ratios,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "splits": {split: list(assignment.subjects(split)) for split in SPLITS},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_split(path: str | Path) -> SplitAssignment:
    """Read an assignment from JSON (does not check for leakage).

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If required keys or splits are missing.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in ("dataset", "seed", "ratios", "splits") if k not in payload]
    if missing:
        raise ValueError(f"{path} is missing keys: {missing}")
    if set(payload["splits"]) != set(SPLITS):
        raise ValueError(f"{path} must list splits {SPLITS}")
    return SplitAssignment(
        dataset=payload["dataset"],
        seed=int(payload["seed"]),
        ratios={k: float(v) for k, v in payload["ratios"].items()},
        splits={k: tuple(str(s) for s in v) for k, v in payload["splits"].items()},
    )


def load_or_create_split(
    path: str | Path,
    subject_ids: Iterable[str],
    *,
    ratios: Mapping[str, float],
    seed: int,
    dataset: str,
) -> tuple[SplitAssignment, bool]:
    """Load the frozen split if it exists, else create and save it.

    Once a split file exists it is never regenerated: a changed seed or
    ratios, a different dataset name, or subjects missing from the file
    raise instead. To re-split deliberately, delete the file by hand (and
    retrain everything trained against the old split).

    Returns:
        The assignment, and whether it was newly created.

    Raises:
        SplitMismatchError: If the existing file disagrees with the arguments.
    """
    path = Path(path)
    subjects = {str(s) for s in subject_ids}
    if not path.exists():
        assignment = subject_independent_split(subjects, ratios, seed, dataset)
        save_split(assignment, path)
        logger.info("Created split %s for %d subjects", path, len(subjects))
        return assignment, True

    assignment = load_split(path)
    wanted = {"dataset": dataset, "seed": seed, "ratios": _validate_ratios(ratios)}
    stored = {
        "dataset": assignment.dataset,
        "seed": assignment.seed,
        "ratios": assignment.ratios,
    }
    if stored != wanted:
        raise SplitMismatchError(
            f"{path} was created with {stored} but the config now says {wanted}. "
            "The split is frozen; delete the file deliberately to re-split."
        )
    new = sorted(subjects - assignment.all_subjects())
    if new:
        raise SplitMismatchError(
            f"Subjects {new} are not in the frozen split {path}. "
            "Delete the file deliberately to re-split with them."
        )
    absent = sorted(assignment.all_subjects() - subjects)
    if absent:
        logger.info(
            "%d split subjects have no data in this run: %s", len(absent), absent
        )
    return assignment, False


def split_memberships(subject_id: str, splits_dir: str | Path) -> list[tuple[str, str]]:
    """``(dataset, split)`` for every saved split file that lists ``subject_id``.

    Empty for a fresh subject: one never used for training, validation or
    testing.
    """
    found = []
    for path in sorted(Path(splits_dir).glob("*_split.json")):
        assignment = load_split(path)
        for split in SPLITS:
            if subject_id in assignment.subjects(split):
                found.append((assignment.dataset, split))
    return found
