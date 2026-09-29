"""Train and compare models on a dataset's windowed table.

Pipeline:
1. load ``<processed_dir>/<dataset>/windows.parquet``;
2. load the frozen subject-independent split (created on first run);
3. **mandatory leakage gate**: ``assign_splits`` runs ``assert_no_leakage``
   and training is aborted with ``LeakageError`` if any subject could reach
   more than one split;
4. train and evaluate (``train_models``; implemented in Phase 6).

Usage:
    python scripts/run_train.py --dataset NAME [--config PATH]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from drowsiness.config import load_config, require, resolve_path
from drowsiness.datasets.split import (
    SPLITS,
    assign_splits,
    load_or_create_split,
    split_path,
)

logger = logging.getLogger("run_train")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, help="Dataset name")
    parser.add_argument(
        "--config", type=Path, help="Config YAML (default: configs/default.yaml)"
    )
    return parser.parse_args(argv)


def log_split_summary(windows: pd.DataFrame) -> None:
    """Log subjects, windows, and class balance per split."""
    for split in SPLITS:
        part = windows[windows["split"] == split]
        trainable = part[part["usable"] & part["label"].notna()]
        drowsy = float((trainable["label"] == 1).mean()) if len(trainable) else 0.0
        logger.info(
            "%-5s: %3d subjects, %5d windows (%d usable+labeled, %.0f%% drowsy)",
            split,
            part["subject_id"].nunique(),
            len(part),
            len(trainable),
            100 * drowsy,
        )


def train_models(windows: pd.DataFrame, config: dict[str, Any]) -> None:
    """Train every model rung and evaluate on validation (Phase 6)."""
    logger.warning("Model training is not implemented yet (Phase 6); stopping.")


def main(argv: list[str] | None = None) -> pd.DataFrame:
    """Run the training pipeline and return the split-assigned windows.

    Raises:
        FileNotFoundError: If the windows table does not exist.
        LeakageError: If the split fails the leakage check (training aborted).
        SplitMismatchError: If the frozen split no longer matches config/data.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    seed = require(config, "seed")
    logger.info("Seed: %d", seed)

    windows_path = (
        resolve_path(require(config, "paths.processed_dir"))
        / args.dataset
        / "windows.parquet"
    )
    if not windows_path.is_file():
        raise FileNotFoundError(f"{windows_path} not found; run run_windows.py first")
    windows = pd.read_parquet(windows_path)

    path = split_path(config, args.dataset)
    assignment, created = load_or_create_split(
        path,
        windows["subject_id"],
        ratios=require(config, "split.ratios"),
        seed=seed,
        dataset=args.dataset,
    )
    logger.info("%s split %s", "Created" if created else "Loaded frozen", path)

    # Mandatory pre-training gate: raises LeakageError and aborts on failure.
    windows = assign_splits(windows, assignment)
    logger.info("Leakage check passed: every subject is in exactly one split")
    log_split_summary(windows)

    train_models(windows, config)
    return windows


if __name__ == "__main__":
    main()
