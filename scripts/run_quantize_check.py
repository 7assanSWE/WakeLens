"""Check exported models against the originals on the validation split (Phase 10).

For every exported model, scores the validation windows with both the
original (joblib) and the exported (numpy, ``embedded.dtype``) model and
writes ``<reports_dir>/<dataset>/quantization_check.csv``: pre- and
post-export metrics side by side with their deltas (accuracy first), the
largest score difference, changed decisions, ``passes``, and the export's
SHA-256 (the device only runs an export whose checksum matches). Rows for
models checked elsewhere (temporal_cnn, by run_train_nn.py) are kept. A model whose
metrics drop by more than ``embedded.max_metric_drop`` fails, and
run_device.py refuses to deploy it.

Datasets trained by run_cv.py have no validation split: pass ``--windows all``
to compare on every usable labeled window instead (an export-parity check
measures numerical agreement with the original model, not generalization).

Usage:
    python scripts/run_quantize_check.py [--dataset nthu_ddd] [--windows val|all]
        [--config PATH]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from drowsiness.config import load_config, require, resolve_path
from drowsiness.datasets.split import assign_splits, load_split, split_path
from drowsiness.embedded.check import quantization_check
from drowsiness.embedded.export import (
    ExportedModel,
    exported_model_path,
    file_sha256,
    quantization_check_path,
)
from drowsiness.models.base import MODEL_FEATURES
from drowsiness.models.ladder import LADDER, load_trained_model, trainable_windows

logger = logging.getLogger("run_quantize_check")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="nthu_ddd", help="Dataset name")
    parser.add_argument(
        "--windows",
        choices=("val", "all"),
        default="val",
        help="Compare on the validation split, or on every usable labeled window",
    )
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Run the check for every exported model; return the report path.

    Raises:
        FileNotFoundError: If nothing has been exported or data is missing.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    embedded = require(config, "embedded")

    windows_path = (
        resolve_path(require(config, "paths.processed_dir"))
        / args.dataset
        / "windows.parquet"
    )
    windows = pd.read_parquet(windows_path)
    if args.windows == "all":
        val = windows[windows["usable"].astype(bool) & windows["label"].notna()]
    else:
        windows = assign_splits(windows, load_split(split_path(config, args.dataset)))
        val = trainable_windows(windows, "val")
    X, y = val[list(MODEL_FEATURES)], val["label"].astype(int).to_numpy()

    rows = []
    for name in LADDER:
        path = exported_model_path(config, args.dataset, name)
        if not path.is_file():
            continue
        exported = ExportedModel.load(path)
        _, original = load_trained_model(config, args.dataset, name)
        row = quantization_check(
            original,
            exported,
            X,
            y,
            threshold=require(config, "evaluation.threshold"),
            metrics=embedded["check_metrics"],
            max_drop=embedded["max_metric_drop"],
        )
        rows.append(
            {
                "model": name,
                "dtype": exported.meta["dtype"],
                "export_sha256": file_sha256(path),
                **row,
            }
        )
        logger.log(
            logging.INFO if row["passes"] else logging.ERROR,
            "%-20s accuracy %.4f -> %.4f (delta %+.4f), max score diff %.2e, "
            "%d decisions changed: %s",
            name,
            row["accuracy_pre"],
            row["accuracy_post"],
            row["accuracy_delta"],
            row["max_abs_score_diff"],
            row["decisions_changed"],
            "PASS" if row["passes"] else f"FAIL ({row['failing_metrics']})",
        )
    if not rows:
        raise FileNotFoundError(
            f"No exported models for {args.dataset}; run run_export.py first"
        )
    out = quantization_check_path(config, args.dataset)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Keep rows this script does not own (temporal_cnn, from run_train_nn.py).
    report = pd.DataFrame(rows)
    if out.is_file():
        previous = pd.read_csv(out)
        others = previous[~previous["model"].isin(report["model"])]
        report = pd.concat([report, others], ignore_index=True)
    report.to_csv(out, index=False)
    blocked = [r["model"] for r in rows if not r["passes"]]
    if blocked:
        logger.error("Blocked from deployment until addressed: %s", ", ".join(blocked))
    logger.info("Wrote %s", out)
    return out


if __name__ == "__main__":
    main()
