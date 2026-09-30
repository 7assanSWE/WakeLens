"""Aggregate live-run logs into reports/field_test_summary.md (Phase 12).

Reads every ``<reports_dir>/device/<run>/`` written by run_device.py and
run_field_test.py, scores runs that carry ground truth, compares them with
the Phase 8 targets and the offline test results in
``<reports_dir>/<dataset>/day_night_report.csv``, and states plainly which
tests have and have not been run.

Usage:
    python scripts/summarize_field_tests.py [--dataset nthu_ddd] [--config PATH]
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from drowsiness.config import load_config, require, resolve_path
from drowsiness.evaluation.field_report import load_runs, render_markdown

logger = logging.getLogger("summarize_field_tests")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset", default="nthu_ddd", help="Dataset whose offline results to compare"
    )
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def offline_values(report_path: Path, metric: str) -> dict[str, float]:
    """Offline test value of ``metric`` per condition (empty if no report)."""
    if not report_path.is_file():
        logger.warning(
            "No offline report at %s; field-offline gaps omitted", report_path
        )
        return {}
    report = pd.read_csv(report_path)
    report = report[report["split"] == "test"]
    return {
        str(c): float(v)
        for c, v in zip(report["condition"], report[metric], strict=True)
    }


def main(argv: list[str] | None = None) -> Path:
    """Write the summary and return its path."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    reports = resolve_path(require(config, "paths.reports_dir"))
    metric = require(config, "evaluation.target_metric")
    runs = load_runs(
        reports / "device",
        require(config, "windowing.label_min_fraction"),
        require(config, "evaluation.threshold"),
    )
    markdown = render_markdown(
        runs,
        targets=require(config, "evaluation.targets"),
        target_metric=metric,
        offline=offline_values(reports / args.dataset / "day_night_report.csv", metric),
        generated=datetime.now(),
    )
    out = reports / "field_test_summary.md"
    out.write_text(markdown, encoding="utf-8")
    logger.info("Summarized %d run(s) into %s", len(runs), out)
    return out


if __name__ == "__main__":
    main()
