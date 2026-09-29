"""Compute a per-frame feature table from a Phase 1 landmark table.

Reads ``<session>.parquet`` and its ``<session>.meta.json`` sidecar (for the
decoded frame count and fps), and writes ``<session>.features.parquet`` plus
``<session>.features.meta.json`` with the gap-policy report, next to the input.

Usage:
    python scripts/run_features.py LANDMARKS.parquet [--config PATH] [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from drowsiness.config import load_config, require
from drowsiness.features.stream import compute_frame_features
from drowsiness.landmarks.table import read_landmark_table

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

    landmark_meta_path = args.landmarks.with_suffix(".meta.json")
    if not landmark_meta_path.is_file():
        raise FileNotFoundError(
            f"Missing {landmark_meta_path}; it is written by run_extract.py "
            "and holds the decoded frame count and fps"
        )
    landmark_meta = json.loads(landmark_meta_path.read_text(encoding="utf-8"))

    out_path = args.landmarks.with_suffix(".features.parquet")
    meta_path = args.landmarks.with_suffix(".features.meta.json")
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{out_path} already exists; pass --overwrite to replace it"
        )

    closed_threshold = require(config, "features.ear_closed_threshold")
    report = compute_frame_features(
        read_landmark_table(args.landmarks),
        decoded_frames=landmark_meta["decoded_frames"],
        fps=landmark_meta["fps"],
        max_gap_frames=require(config, "features.max_gap_frames"),
        closed_threshold=closed_threshold,
    )

    report.stream.to_parquet(out_path, index=False)
    meta = {
        "source": args.landmarks.name,
        "frames": len(report.stream),
        "ear_closed_threshold": closed_threshold,
        **report.summary(),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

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
