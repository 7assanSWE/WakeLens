"""Combine several datasets' windows tables into one, safely.

Pooling is only meaningful when every person is counted once: subject IDs
must be dataset-qualified (``uta-01``, ``nthuv-001``) so two datasets can
never merge different people under one ID, and the same people must never
enter twice under two IDs (the Kaggle NTHU-DDD subset and the original
videos are the same recordings, so they are never pooled together).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from drowsiness.config import require, resolve_path
from drowsiness.datasets.index import load_folds
from drowsiness.windowing.windows import STAT_NAMES, WINDOW_ID_COLUMNS

logger = logging.getLogger(__name__)

# Datasets holding the same people: pooling them would count them twice.
OVERLAPPING_SOURCES: tuple[frozenset[str], ...] = (
    frozenset({"nthu_ddd", "nthu_video"}),
)
NON_TAG_COLUMNS: frozenset[str] = frozenset(
    {*WINDOW_ID_COLUMNS, *STAT_NAMES, "label", "label_fraction", "usable", "split"}
)


def pool_windows(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Concatenate windows tables, tagging each row with its ``source``.

    Condition tags missing from a source become ``"unknown"`` there, so a
    per-condition report never silently drops a source.

    Raises:
        ValueError: On overlapping sources, or a subject ID found in two
            sources.
    """
    names = set(tables)
    for overlap in OVERLAPPING_SOURCES:
        if overlap <= names:
            raise ValueError(
                f"Sources {sorted(overlap)} contain the same people; pool only one"
            )
    owners: dict[str, str] = {}
    for name, table in tables.items():
        for subject in table["subject_id"].astype(str).unique():
            if subject in owners:
                raise ValueError(
                    f"Subject {subject!r} is in both {owners[subject]} and {name}; "
                    "use dataset-qualified subject IDs"
                )
            owners[subject] = name
    parts = [table.assign(source=name) for name, table in tables.items()]
    pooled = pd.concat(parts, ignore_index=True)
    for column in pooled.columns:
        if column not in NON_TAG_COLUMNS and (
            pooled[column].dtype == object
            or pd.api.types.is_string_dtype(pooled[column])
        ):
            pooled[column] = pooled[column].fillna("unknown")
    pooled["label"] = pooled["label"].astype("Int64")
    return pooled


def merge_folds(
    folds: Sequence[Mapping[str, Sequence[str]]],
) -> dict[str, list[str]]:
    """Merge several sources' fold maps by fold name (``"1"`` with ``"1"``)."""
    merged: dict[str, list[str]] = {}
    for fold_map in folds:
        for name, subjects in fold_map.items():
            merged.setdefault(str(name), []).extend(str(s) for s in subjects)
    return {k: sorted(v) for k, v in merged.items()}


def windows_path(config: dict[str, Any], dataset: str) -> Path:
    """``<processed_dir>/<dataset>/windows.parquet``."""
    return (
        resolve_path(require(config, "paths.processed_dir"))
        / dataset
        / "windows.parquet"
    )


def load_windows(config: dict[str, Any], dataset: str) -> pd.DataFrame:
    """A dataset's windows table.

    Raises:
        FileNotFoundError: If it has not been built (run_windows.py).
    """
    path = windows_path(config, dataset)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run run_windows.py first")
    return pd.read_parquet(path)


def dataset_folds(config: dict[str, Any], dataset: str) -> dict[str, list[str]] | None:
    """A dataset's predefined subject folds, if any.

    Looked up in ``datasets.<name>.folds_path``, then ``folds.json`` next to
    its windows table (written by pool_windows.py).
    """
    entry = config["datasets"].get(dataset, {})
    candidates = []
    if entry.get("folds_path"):
        candidates.append(resolve_path(entry["folds_path"]))
    candidates.append(windows_path(config, dataset).with_name("folds.json"))
    for path in candidates:
        if path.is_file():
            logger.info("Using predefined folds %s", path)
            return load_folds(path)
    return None
