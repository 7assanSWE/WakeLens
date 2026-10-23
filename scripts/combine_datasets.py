"""Merge datasets' windowed tables into one dataset for joint training.

Reads ``<processed_dir>/<name>/windows.parquet`` and the frozen split of
every dataset given, and writes ``<processed_dir>/<output>/windows.parquet``
and ``<splits_dir>/<output>_split.json`` (the union of the input splits;
never overwritten). Then train and evaluate the output like any dataset:

    python scripts/combine_datasets.py --datasets nthu_ddd drozy --output combined
    python scripts/run_train.py --dataset combined
    python scripts/run_eval_conditions.py --dataset combined --condition source_lighting
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from drowsiness.config import load_config, require, resolve_path
from drowsiness.datasets.combine import combine_splits, combine_windows
from drowsiness.datasets.split import (
    SplitMismatchError,
    load_split,
    save_split,
    split_path,
)

logger = logging.getLogger("combine_datasets")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", required=True, help="Inputs")
    parser.add_argument("--output", required=True, help="Combined dataset name")
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Write the combined windows (and split, if new); return the windows path.

    Raises:
        FileNotFoundError: If an input's windows table or split is missing.
        SplitMismatchError: If an existing combined split differs from the
            union of the input splits.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    processed = resolve_path(require(config, "paths.processed_dir"))

    tables = {}
    for name in args.datasets:
        path = processed / name / "windows.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run run_windows.py first")
        tables[name] = pd.read_parquet(path)
    assignment = combine_splits(
        {name: load_split(split_path(config, name)) for name in args.datasets},
        args.output,
    )

    out_split = split_path(config, args.output)
    if out_split.exists():
        stored = load_split(out_split)
        # Same subjects per split, in any order (the --datasets order may differ).
        if {k: set(v) for k, v in stored.splits.items()} != {
            k: set(v) for k, v in assignment.splits.items()
        }:
            raise SplitMismatchError(
                f"{out_split} differs from the union of the input splits; "
                "delete it deliberately to rebuild"
            )
    else:
        save_split(assignment, out_split)

    windows = combine_windows(tables)
    out = processed / args.output / "windows.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    windows.to_parquet(out, index=False)
    for name, table in tables.items():
        logger.info(
            "%-10s %5d windows, %2d subjects",
            name,
            len(table),
            table["subject_id"].nunique(),
        )
    logger.info("Wrote %d windows to %s and split %s", len(windows), out, out_split)
    return out


if __name__ == "__main__":
    main()
