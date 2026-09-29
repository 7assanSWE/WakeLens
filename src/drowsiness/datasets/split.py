"""Subject-independent train/val/test splitting.

Every subject is assigned to exactly one split, so no person's windows are
seen in training and then scored in validation or test. The assignment is a
split-to-subjects mapping (the same shape as the JSON file on disk) so that
a corrupted assignment - one subject in two splits - is representable and
caught by :func:`assert_no_leakage` rather than silently deduplicated.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

SPLITS: tuple[str, ...] = ("train", "val", "test")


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
