"""Train on several datasets at once by merging their windowed tables.

Each dataset keeps its own frozen split: the combined split is the union of
the per-dataset splits, so a combined model is validated and tested on the
same people as the single-dataset models and the two can be compared. Subject
IDs are prefixed with the dataset name (``drozy-02``) because different
datasets reuse the same numbers.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from drowsiness.datasets.split import SPLITS, SplitAssignment

SOURCE_COLUMN = "source"


def prefixed(dataset: str, subject_id: str) -> str:
    """``<dataset>-<subject>``, unique across datasets."""
    return f"{dataset}-{subject_id}"


def combine_windows(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack windowed tables, prefixing subject IDs and tagging each row.

    Adds ``source`` (the dataset name) and ``source_lighting`` (e.g.
    ``drozy_night``) so results can be reported per dataset and condition.
    Columns only one dataset has (``glasses``, ``kss``) are empty elsewhere.

    Raises:
        ValueError: If no tables are given or one lacks a ``lighting`` column.
    """
    if not tables:
        raise ValueError("No datasets to combine")
    parts = []
    for dataset, table in tables.items():
        if "lighting" not in table.columns:
            raise ValueError(f"{dataset} windows have no 'lighting' column")
        part = table.copy()
        part["subject_id"] = [
            prefixed(dataset, s) for s in part["subject_id"].astype(str)
        ]
        part[SOURCE_COLUMN] = dataset
        part["source_lighting"] = dataset + "_" + part["lighting"].astype(str)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def combine_splits(
    assignments: Mapping[str, SplitAssignment], dataset: str
) -> SplitAssignment:
    """Union of the per-dataset frozen splits, with prefixed subject IDs.

    Raises:
        ValueError: If the splits were made with different seeds or ratios.
    """
    if not assignments:
        raise ValueError("No splits to combine")
    first = next(iter(assignments.values()))
    for name, assignment in assignments.items():
        if (assignment.seed, assignment.ratios) != (first.seed, first.ratios):
            raise ValueError(
                f"{name} split uses seed/ratios {assignment.seed}/{assignment.ratios}, "
                f"not {first.seed}/{first.ratios}"
            )
    return SplitAssignment(
        dataset=dataset,
        seed=first.seed,
        ratios=dict(first.ratios),
        splits={
            split: tuple(
                prefixed(name, s)
                for name, assignment in assignments.items()
                for s in assignment.subjects(split)
            )
            for split in SPLITS
        },
    )
