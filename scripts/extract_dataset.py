"""Run Phase 1-2 on every session of a frame-sequence dataset.

Covers landmarks and per-frame features for datasets indexed by
prepare_nthu_ddd.py (frame lists) or prepare_drozy.py (videos, each at its
own container frame rate). Reads ``<root>/sequences.csv`` and each session's
frame list or video, and writes the same outputs as run_extract.py + run_features.py to
``<processed_dir>/<dataset>/<subject>/<session>.*``. Sessions whose feature
table already exists are skipped, so an interrupted run can be resumed.
Writes ``<processed_dir>/<dataset>/extraction_summary.csv``.

Usage:
    python scripts/extract_dataset.py [--dataset nthu_ddd] [--workers 4]
        [--overwrite] [--config PATH]
"""

from __future__ import annotations

import argparse
import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from drowsiness.config import load_config, require, resolve_path
from drowsiness.datasets.processing import (
    SequenceJob,
    features_path,
    process_sequence,
)
from drowsiness.landmarks.table import landmark_table_path

logger = logging.getLogger("extract_dataset")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="nthu_ddd", help="Dataset name")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Parallel sessions (each loads its own landmark model)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Redo done sessions")
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def build_jobs(
    config: dict, dataset: str, overwrite: bool
) -> tuple[list[SequenceJob], int]:
    """One job per session still to process; also returns how many were skipped.

    Raises:
        FileNotFoundError: If the index or a frame list is missing.
    """
    entry = require(config, f"datasets.{dataset}")
    root = resolve_path(entry["root"])
    manifest_path = root / "sequences.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{manifest_path} not found; run prepare_nthu_ddd.py (or prepare_drozy.py)"
        )
    manifest = pd.read_csv(manifest_path, dtype={"subject_id": str, "session_id": str})
    videos = "video" in manifest.columns

    jobs, skipped = [], 0
    for row in manifest.itertuples(index=False):
        out = landmark_table_path(config, dataset, row.subject_id, row.session_id)
        if features_path(out).exists() and not overwrite:
            skipped += 1
            continue
        if videos:
            jobs.append(
                SequenceJob(
                    dataset=dataset,
                    subject_id=row.subject_id,
                    session_id=row.session_id,
                    frame_paths=(),
                    fps=float(row.fps),
                    out_path=out,
                    config=config,
                    video_path=str(resolve_path(entry["videos_dir"]) / row.video),
                )
            )
            continue
        frames_dir = resolve_path(entry["frames_dir"])
        names = (root / row.list).read_text(encoding="utf-8").split()
        if len(names) != row.frames:
            raise ValueError(
                f"{row.list} lists {len(names)} frames, manifest says {row.frames}"
            )
        jobs.append(
            SequenceJob(
                dataset=dataset,
                subject_id=row.subject_id,
                session_id=row.session_id,
                frame_paths=tuple(str(frames_dir / name) for name in names),
                fps=float(entry["fps"]),
                out_path=out,
                config=config,
            )
        )
    return jobs, skipped


def main(argv: list[str] | None = None) -> Path:
    """Process all pending sessions; return the summary CSV path."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    jobs, skipped = build_jobs(config, args.dataset, args.overwrite)
    logger.info(
        "%d sessions to process (%d already done) with %d worker(s)",
        len(jobs),
        skipped,
        args.workers,
    )

    rows = []
    if args.workers <= 1:
        for i, job in enumerate(jobs, 1):
            rows.append(process_sequence(job))
            logger.info(
                "[%d/%d] %s/%s done", i, len(jobs), job.subject_id, job.session_id
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_sequence, job): job for job in jobs}
            for i, future in enumerate(as_completed(futures), 1):
                job = futures[future]
                rows.append(future.result())
                logger.info(
                    "[%d/%d] %s/%s done", i, len(jobs), job.subject_id, job.session_id
                )

    out_dir = resolve_path(require(config, "paths.processed_dir")) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "extraction_summary.csv"
    new = pd.DataFrame(rows)
    if summary_path.is_file() and not new.empty:
        old = pd.read_csv(summary_path, dtype={"subject_id": str, "session_id": str})
        keys = set(zip(new["subject_id"], new["session_id"], strict=True))
        old = old[
            [
                k not in keys
                for k in zip(old["subject_id"], old["session_id"], strict=True)
            ]
        ]
        new = pd.concat([old, new], ignore_index=True)
    if not new.empty:
        new.sort_values(["subject_id", "session_id"]).to_csv(summary_path, index=False)
        worst = new.sort_values("failure_rate", ascending=False).iloc[0]
        logger.info(
            "Summary: %d sessions, mean face-detection failure %.1f%%, worst %s/%s "
            "at %.1f%%, %d low-confidence",
            len(new),
            100 * new["failure_rate"].mean(),
            worst["subject_id"],
            worst["session_id"],
            100 * worst["failure_rate"],
            int(new["low_confidence"].sum()),
        )
    return summary_path


if __name__ == "__main__":
    main()
