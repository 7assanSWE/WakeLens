"""Write a synthetic dataset in the Phase 2 on-disk layout (no video needed).

Creates ``<processed_dir>/<dataset>/<subject>/<session>.features.parquet``
(+ meta) and ``<raw_dir>/<dataset>/labels.csv`` + ``sessions.csv``, ready for
``run_windows.py`` and ``run_train.py``. For pipeline testing only; see
``drowsiness.datasets.synthetic``.

Usage:
    python scripts/make_synthetic_dataset.py [--dataset synthetic]
        [--subjects 20] [--duration-s 180] [--config PATH] [--overwrite]
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

from drowsiness.config import load_config, require, resolve_path
from drowsiness.datasets.synthetic import generate_dataset, write_dataset

logger = logging.getLogger("make_synthetic_dataset")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="synthetic", help="Dataset name")
    parser.add_argument("--subjects", type=int, default=20, help="Number of subjects")
    parser.add_argument(
        "--duration-s", type=float, default=180.0, help="Session length"
    )
    parser.add_argument("--config", type=Path, help="Config YAML")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing data"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Generate and write the dataset; return its processed directory.

    Raises:
        FileExistsError: If the dataset exists and ``--overwrite`` was not given.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    seed = require(config, "seed")

    dataset_dir = resolve_path(require(config, "paths.processed_dir")) / args.dataset
    raw_dir = resolve_path(require(config, "paths.raw_dir")) / args.dataset
    if dataset_dir.exists() or raw_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{dataset_dir} or {raw_dir} exists; pass --overwrite to replace"
            )
        shutil.rmtree(dataset_dir, ignore_errors=True)
        shutil.rmtree(raw_dir, ignore_errors=True)

    sessions = generate_dataset(
        args.subjects,
        seed=seed,
        duration_s=args.duration_s,
        calibration_s=require(config, "calibration.duration_s"),
    )
    write_dataset(sessions, dataset_dir, raw_dir)
    logger.info(
        "Wrote %d synthetic sessions (%d subjects, seed %d) to %s and labels to %s",
        len(sessions),
        args.subjects,
        seed,
        dataset_dir,
        raw_dir,
    )
    return dataset_dir


if __name__ == "__main__":
    main()
