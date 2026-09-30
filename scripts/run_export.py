"""Export trained models to the numpy-only on-device format (Phase 10).

Writes ``<exported_dir>/<dataset>/<model>.npz`` for every rung trained by
run_train.py (or only ``--model``), with parameters in ``embedded.dtype``.
Run run_quantize_check.py afterwards: an exported model may only be deployed
once it passes.

Usage:
    python scripts/run_export.py [--dataset nthu_ddd] [--model NAME] [--config PATH]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from drowsiness.config import load_config, require
from drowsiness.embedded.export import exported_model_path, save_exported
from drowsiness.models.ladder import LADDER, load_trained_model

logger = logging.getLogger("run_export")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="nthu_ddd", help="Dataset name")
    parser.add_argument("--model", help="Export only this rung (default: all)")
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[Path]:
    """Export the models and return the written paths."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    dtype = require(config, "embedded.dtype")
    written = []
    for name in [args.model] if args.model else LADDER:
        _, model = load_trained_model(config, args.dataset, name)
        path = save_exported(
            model,
            exported_model_path(config, args.dataset, name),
            name=name,
            dtype=dtype,
        )
        logger.info(
            "Exported %-20s -> %s (%.1f KB)", name, path, path.stat().st_size / 1024
        )
        written.append(path)
    logger.info("Next: python scripts/run_quantize_check.py --dataset %s", args.dataset)
    return written


if __name__ == "__main__":
    main()
