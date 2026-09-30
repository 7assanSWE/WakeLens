"""Compute a per-frame feature table from a Phase 1 landmark table.

Reads ``<session>.parquet`` and its ``<session>.meta.json`` sidecar (for the
decoded frame count and fps), and writes ``<session>.features.parquet`` plus
``<session>.features.meta.json`` with the gap-policy report, next to the input.

Usage:
    python scripts/run_features.py LANDMARKS.parquet [--config PATH] [--overwrite]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from drowsiness.config import load_config
from drowsiness.datasets.processing import (
    compute_and_save_features,
    features_path,
)

logger = logging.getLogger("run_features")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("landmarks", type=Path, help="Landmark table from run_extract")
    parser.add_argument(
        "--config", type=Path, help="Config YAML (default: configs/default.yaml)"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing output"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Compute features for one session and return the feature table path.

    Raises:
        FileNotFoundError: If the landmark table or its meta sidecar is missing.
        FileExistsError: If the output exists and ``--overwrite`` was not given.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)

    out_path = features_path(args.landmarks)
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{out_path} already exists; pass --overwrite to replace it"
        )
    out_path, report = compute_and_save_features(args.landmarks, config)

    if report.low_confidence:
        logger.warning(
            "%s: low confidence, longest face gap %d frames > limit %d",
            args.landmarks.name,
            report.longest_gap_frames,
            report.max_gap_frames,
        )
    logger.info(
        "Wrote %d frames (%d held) to %s",
        len(report.stream),
        report.held_frames,
        out_path,
    )
    return out_path


if __name__ == "__main__":
    main()
