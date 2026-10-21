"""Write the ICS specification compliance report for a trained dataset or experiment.

Reads the cross-validation reports (``<reports_dir>/<dataset>/cv/`` from
run_cv.py, or ``<reports_dir>/experiments/<name>/`` from run_experiment.py),
the dataset's ``windows.meta.json`` (calibration) and a device run's
``summary.json`` (``--device-run``, default: the newest under
``<reports_dir>/device/``), and writes ``spec_compliance.md`` next to the
reports. See :mod:`drowsiness.evaluation.spec_report` for the verdict rules.

Usage:
    python scripts/spec_report.py (--dataset NAME | --experiment NAME)
        [--device-run DIR] [--config PATH]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from drowsiness.config import load_config, require, resolve_path
from drowsiness.evaluation.spec_report import (
    accuracy_spec,
    calibration_spec,
    device_specs,
    render_markdown,
)

logger = logging.getLogger("spec_report")

# Condition reports, most authoritative first: a holdout or transfer test is
# a single untouched evaluation; out-of-fold CV is pooled over folds.
ACCURACY_SOURCES: tuple[tuple[str, str], ...] = (
    ("holdout_conditions_lighting.csv", "holdout subjects (final test)"),
    ("transfer_conditions_lighting.csv", "transfer test (other dataset)"),
    ("conditions_lighting.csv", "subject-grouped CV, out-of-fold"),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dataset", help="Dataset evaluated by run_cv.py")
    group.add_argument("--experiment", help="Experiment run by run_experiment.py")
    parser.add_argument("--device-run", type=Path, help="Device log directory")
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def latest_device_run(reports: Path) -> Path | None:
    """Newest ``reports/device/<run>/`` holding a summary.json."""
    runs = sorted((reports / "device").glob("*/summary.json"))
    return runs[-1].parent if runs else None


def read_json(path: Path) -> dict[str, Any] | None:
    """Parsed JSON, or None if the file is missing."""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def main(argv: list[str] | None = None) -> Path:
    """Write the report and return its path.

    Raises:
        FileNotFoundError: If the evaluation directory does not exist.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    reports = resolve_path(require(config, "paths.reports_dir"))
    if args.dataset:
        out_dir = reports / args.dataset / "cv"
        datasets = [args.dataset]
    else:
        out_dir = reports / "experiments" / args.experiment
        meta = read_json(out_dir / "cv_meta.json") or read_json(
            out_dir / "transfer_meta.json"
        )
        experiment = (meta or {}).get("experiment", {})
        datasets = list(experiment.get("test") or [])
    if not out_dir.is_dir():
        raise FileNotFoundError(f"{out_dir} not found; run the evaluation first")

    targets = require(config, "evaluation.targets")
    min_subjects = require(config, "evaluation.min_subjects_for_claim")
    results, notes = [], []
    found_accuracy = False
    for name, label in ACCURACY_SOURCES:
        path = out_dir / name
        if not path.is_file():
            continue
        found_accuracy = True
        table = pd.read_csv(path)
        for spec, condition in (("Spec 6", "day"), ("Spec 5", "night")):
            results.append(
                accuracy_spec(
                    spec,
                    condition,
                    float(targets[condition]),
                    table,
                    source=label,
                    min_subjects=min_subjects,
                )
            )
    if not found_accuracy:
        for spec, condition in (("Spec 6", "day"), ("Spec 5", "night")):
            results.append(
                accuracy_spec(
                    spec,
                    condition,
                    float(targets[condition]),
                    None,
                    source=str(out_dir),
                    min_subjects=min_subjects,
                )
            )

    processed = resolve_path(require(config, "paths.processed_dir"))
    windows_meta: dict[str, Any] | None = None
    if len(datasets) == 1:
        windows_meta = read_json(processed / datasets[0] / "windows.meta.json")
    elif datasets:
        windows_meta = {
            "sources": {
                d: read_json(processed / d / "windows.meta.json") or {}
                for d in datasets
            }
        }
    device_dir = args.device_run or latest_device_run(reports)
    device = read_json(device_dir / "summary.json") if device_dir else None
    if device is not None:
        device["_run"] = device_dir.name
    specs = require(config, "specs")
    results.append(
        calibration_spec(
            windows_meta,
            device,
            limit_s=specs["calibration_limit_s"],
            duration_s=require(config, "calibration.duration_s"),
        )
    )
    results += device_specs(
        device, min_fps=specs["min_fps"], max_frame_ms=specs["max_frame_ms"]
    )

    summary = read_json(out_dir / "cv_meta.json") or read_json(
        out_dir / "transfer_meta.json"
    )
    if summary:
        notes.append(f"Model: {summary.get('chosen_rung')}.")
    notes += [
        "Accuracy is measured on windows of people the model never trained on. "
        "Day/night rows with different people or drowsy rates are not a pure "
        "lighting effect: see the per-condition subject counts.",
        "Integrated Specs 1-2 (alert within 1 s of detection) are measured on "
        "the assembled device with its alert hardware, not from these logs.",
    ]
    if any(d.startswith("synthetic") for d in datasets):
        notes.insert(
            0,
            "SYNTHETIC DATA: this run only checks the pipeline; its verdicts say "
            "nothing about real-world performance.",
        )
    if device is not None and str(device.get("source", "")).startswith("replay"):
        notes.append(
            "The device run replays recorded frames: it exercises the software "
            "timing but is not a live-camera field test."
        )
    path = out_dir / "spec_compliance.md"
    title = f"ICS specification compliance: {args.dataset or args.experiment}"
    path.write_text(render_markdown(title, results, notes), encoding="utf-8")
    for r in results:
        logger.info("%-7s %-22s %s", r.spec, r.verdict, r.measured)
    logger.info("Wrote %s", path)
    return path


if __name__ == "__main__":
    main()
