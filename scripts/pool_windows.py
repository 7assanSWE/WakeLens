"""Pool several datasets' windows tables into one dataset for training.

Reads ``<processed_dir>/<source>/windows.parquet`` for every source, tags
each window with its ``source``, refuses overlapping sources or colliding
subject IDs (see :mod:`drowsiness.datasets.pooling`), and writes
``<processed_dir>/<name>/windows.parquet``, ``windows.meta.json`` (the
sources' own reports, for calibration statistics) and ``folds.json`` (the
sources' predefined folds merged by name; subjects without one are dealt
into folds by run_cv.py).

Usage:
    python scripts/pool_windows.py [--name pooled_nthu_uta]
        [--sources nthu_video uta_rldd] [--config PATH] [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from drowsiness.config import load_config, require
from drowsiness.datasets.pooling import (
    dataset_folds,
    load_windows,
    merge_folds,
    pool_windows,
    windows_path,
)

logger = logging.getLogger("pool_windows")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="pooled_nthu_uta", help="Pooled dataset")
    parser.add_argument(
        "--sources", nargs="+", help="Datasets (default: datasets.<name>.sources)"
    )
    parser.add_argument("--config", type=Path, help="Config YAML")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing output"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Pool the sources and return the pooled windows path.

    Raises:
        FileExistsError: If the output exists and ``--overwrite`` was not given.
        ValueError: If the sources overlap or share subject IDs.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    sources = args.sources or require(config, f"datasets.{args.name}.sources")
    out_path = windows_path(config, args.name)
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"{out_path} exists; pass --overwrite to replace it")

    pooled = pool_windows({name: load_windows(config, name) for name in sources})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pooled.to_parquet(out_path, index=False)

    metas = {}
    for name in sources:
        meta_path = windows_path(config, name).with_name("windows.meta.json")
        if meta_path.is_file():
            metas[name] = json.loads(meta_path.read_text(encoding="utf-8"))
    (out_path.with_name("windows.meta.json")).write_text(
        json.dumps({"dataset": args.name, "sources": metas}, indent=2) + "\n",
        encoding="utf-8",
    )
    folds = [f for f in (dataset_folds(config, n) for n in sources) if f]
    folds_path = out_path.with_name("folds.json")
    if folds:
        folds_path.write_text(
            json.dumps(merge_folds(folds), indent=2) + "\n", encoding="utf-8"
        )
    elif folds_path.exists():
        folds_path.unlink()

    for name, part in pooled.groupby("source"):
        logger.info(
            "%-12s %4d subjects, %6d windows (%d labeled)",
            name,
            part["subject_id"].nunique(),
            len(part),
            int(part["label"].notna().sum()),
        )
    logger.info("Wrote %s", out_path)
    return out_path


if __name__ == "__main__":
    main()
