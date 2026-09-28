"""Extract per-frame face landmarks from a video into a Parquet landmark table.

Writes ``<processed_dir>/<dataset>/<subject>/<session>.parquet`` plus a
``<session>.meta.json`` sidecar with the extraction stats (including the
detection-failure rate).

Usage:
    python scripts/run_extract.py VIDEO --dataset NAME --subject ID
        [--session NAME] [--fps FPS] [--config PATH] [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from drowsiness.config import load_config, require
from drowsiness.landmarks.extractor import LandmarkExtractor
from drowsiness.landmarks.table import landmark_table_path, write_landmark_table
from drowsiness.landmarks.video import extract_video

logger = logging.getLogger("run_extract")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path, help="Input video file")
    parser.add_argument("--dataset", required=True, help="Dataset name, e.g. nthu_ddd")
    parser.add_argument("--subject", required=True, help="Subject ID")
    parser.add_argument("--session", help="Session name (default: video file stem)")
    parser.add_argument("--fps", type=float, help="Override the video's frame rate")
    parser.add_argument(
        "--config", type=Path, help="Config YAML (default: configs/default.yaml)"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing output"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Run extraction for one video and return the landmark table path.

    Raises:
        FileExistsError: If the output exists and ``--overwrite`` was not given.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)

    session = args.session or args.video.stem
    out_path = landmark_table_path(config, args.dataset, args.subject, session)
    meta_path = out_path.with_suffix(".meta.json")
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{out_path} already exists; pass --overwrite to replace it"
        )

    with LandmarkExtractor.from_config(config) as extractor:
        table, stats = extract_video(
            args.video,
            extractor,
            fps=args.fps,
            warn_failure_rate=require(config, "landmarks.warn_failure_rate"),
        )

    write_landmark_table(table, out_path)
    meta = {
        "dataset": args.dataset,
        "subject": args.subject,
        "session": session,
        "model_sha256": require(config, "landmarks.model_sha256"),
        **stats.to_dict(),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Wrote %d rows to %s", len(table), out_path)
    return out_path


if __name__ == "__main__":
    main()
