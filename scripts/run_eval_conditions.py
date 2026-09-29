"""Evaluate the chosen model separately per condition (day vs night by default).

Loads the windows table and the frozen split (re-running the leakage check),
picks the model (default: best validation rung in baseline_comparison.csv by
``models.selection_metric``; ties go to the simpler rung), evaluates it on
the chosen split (default: test) once per ``evaluation.condition_column``
value, checks the per-condition targets, and runs the confound check.

Writes ``<reports_dir>/<dataset>/day_night_report.csv`` (for ``lighting``;
``<condition>_report.csv`` otherwise) and a matching ``*_confounds.json``.

Usage:
    python scripts/run_eval_conditions.py --dataset NAME [--model NAME]
        [--split test|val] [--condition COLUMN] [--config PATH]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from drowsiness.config import load_config, require, resolve_path
from drowsiness.datasets.split import assign_splits, load_split, split_path
from drowsiness.evaluation.conditions import (
    check_targets,
    condition_confounds,
    evaluate_by_condition,
)

logger = logging.getLogger("run_eval_conditions")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, help="Dataset name")
    parser.add_argument("--model", help="Model name (default: best on validation)")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--condition", help="Condition column (default: config)")
    parser.add_argument(
        "--config", type=Path, help="Config YAML (default: configs/default.yaml)"
    )
    return parser.parse_args(argv)


def choose_model(comparison: pd.DataFrame, metric: str) -> str:
    """Best rung by validation ``metric``; ties go to the lower (simpler) rung.

    Raises:
        ValueError: If no rung has a defined value for ``metric``.
    """
    ranked = comparison.dropna(subset=[metric]).sort_values(
        [metric, "rung"], ascending=[False, True]
    )
    if ranked.empty:
        raise ValueError(f"No model has a defined validation {metric}")
    return str(ranked.iloc[0]["model"])


def report_name(condition: str) -> str:
    """``day_night`` for the lighting condition, else the column name."""
    return "day_night" if condition == "lighting" else condition


def main(argv: list[str] | None = None) -> Path:
    """Run the per-condition evaluation and return the report CSV path.

    Raises:
        FileNotFoundError: If the windows table, split, comparison table, or
            model file is missing (run run_windows / run_train first).
        LeakageError: If the split fails the leakage check.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    condition = args.condition or require(config, "evaluation.condition_column")
    threshold = require(config, "evaluation.threshold")
    reports = resolve_path(require(config, "paths.reports_dir")) / args.dataset

    windows_path = (
        resolve_path(require(config, "paths.processed_dir"))
        / args.dataset
        / "windows.parquet"
    )
    if not windows_path.is_file():
        raise FileNotFoundError(f"{windows_path} not found; run run_windows.py first")
    assignment = load_split(split_path(config, args.dataset))
    windows = assign_splits(pd.read_parquet(windows_path), assignment)
    logger.info("Leakage check passed")

    comparison_path = reports / "baseline_comparison.csv"
    if not comparison_path.is_file():
        raise FileNotFoundError(f"{comparison_path} not found; run run_train.py first")
    comparison = pd.read_csv(comparison_path)
    model_name = args.model or choose_model(
        comparison, require(config, "models.selection_metric")
    )
    model_path = (
        resolve_path(require(config, "paths.models_dir"))
        / args.dataset
        / f"{model_name}.joblib"
    )
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file {model_path} not found")
    model = joblib.load(model_path)
    logger.info(
        "Evaluating %s on the %s split by %s", model_name, args.split, condition
    )

    part = windows[windows["split"] == args.split]
    results = evaluate_by_condition(model, part, condition, threshold)
    confounds = condition_confounds(
        part, condition, require(config, "evaluation.max_drowsy_rate_gap")
    )
    targets: dict[str, Any] = require(config, "evaluation.targets")
    target_metric = require(config, "evaluation.target_metric")
    checks = check_targets(
        results, {k: v for k, v in targets.items() if k in results}, target_metric
    )

    rows = []
    for value, report in results.items():
        info = confounds["per_condition"][value]
        check = checks.get(value, {})
        rows.append(
            {
                "dataset": args.dataset,
                "model": model_name,
                "split": args.split,
                "condition_column": condition,
                "condition": value,
                "subjects": info["subjects"],
                "drowsy_rate": info["drowsy_rate"],
                **report,
                "target_metric": target_metric,
                "target": check.get("target"),
                "meets_target": check.get("meets_target"),
            }
        )
    reports.mkdir(parents=True, exist_ok=True)
    name = report_name(condition)
    report_path = reports / f"{name}_report.csv"
    pd.DataFrame(rows).to_csv(report_path, index=False)
    confounds_path = reports / f"{name}_confounds.json"
    confounds_path.write_text(
        json.dumps({"model": model_name, "split": args.split, **confounds}, indent=2),
        encoding="utf-8",
    )

    for row in rows:
        verdict = {True: "meets", False: "MISSES", None: "no target"}[
            row["meets_target"]
        ]
        logger.info(
            "%s=%-6s %s %.3f (target %s: %s)  ROC-AUC %.3f  n=%d subjects=%d",
            condition,
            row["condition"],
            target_metric,
            row[target_metric],
            row["target"],
            verdict,
            row["roc_auc"],
            row["n"],
            row["subjects"],
        )
    for warning in confounds["warnings"]:
        logger.warning("Confound: %s", warning)
    logger.info("Wrote %s and %s", report_path, confounds_path)
    return report_path


if __name__ == "__main__":
    main()
