"""How often eye closures reach candidate alert thresholds (eye-closure WARNING).

Rebuilds every calibrated session's eye closures with the live rule
(``EAR / calibration baseline < features.ear_norm_closed_threshold``) and
counts, per candidate threshold, the closures that would raise an alert in
alert footage (false alarms per hour) and in drowsy footage. Subjects are
grouped as ``train+val`` (where a threshold may be chosen) and ``test``
(reported separately, so the choice does not peek at the test subject).

Needs run_windows.py to have run (calibration baselines in windows.meta.json).
Writes ``<reports_dir>/<dataset>/eye_closure_thresholds.csv``.

Usage:
    python scripts/analyze_eye_closures.py [--dataset nthu_ddd]
        [--thresholds 0.5 0.8 1.0 ...] [--config PATH]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from drowsiness.config import load_config, require, resolve_path
from drowsiness.datasets.split import load_split, split_path
from drowsiness.evaluation.closures import closure_episodes, threshold_table
from drowsiness.windowing.labels import frame_labels, load_label_intervals

logger = logging.getLogger("analyze_eye_closures")
FEATURES_SUFFIX = ".features.parquet"
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="nthu_ddd", help="Dataset name")
    parser.add_argument(
        "--thresholds", type=float, nargs="+", default=THRESHOLDS, help="Seconds"
    )
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Count closures per threshold and group; return the report path.

    Raises:
        FileNotFoundError: If run_windows.py has not been run for the dataset.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    dataset_dir = resolve_path(require(config, "paths.processed_dir")) / args.dataset
    meta_path = dataset_dir / "windows.meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} not found; run run_windows.py first")
    sessions = json.loads(meta_path.read_text(encoding="utf-8"))["sessions"]
    closed_threshold = require(config, "features.ear_norm_closed_threshold")
    intervals = load_label_intervals(
        resolve_path(require(config, f"datasets.{args.dataset}.labels_path"))
    )
    split = load_split(split_path(config, args.dataset))
    group_of = {s: "test" for s in split.subjects("test")}
    group_of.update({s: "train+val" for s in split.subjects("train")})
    group_of.update({s: "train+val" for s in split.subjects("val")})

    episodes, hours = [], {}
    for key, entry in sorted(sessions.items()):
        calibration = entry["calibration"]
        if not calibration["is_acceptable"]:
            continue
        subject_id, session_id = key.split("/", 1)
        group = group_of.get(subject_id)
        if group is None:
            logger.warning("%s: subject not in the split; skipped", key)
            continue
        stream = pd.read_parquet(
            dataset_dir / subject_id / f"{session_id}{FEATURES_SUFFIX}"
        )
        t_ms = stream["timestamp_ms"].to_numpy()
        fps = 1000.0 / float(np.median(np.diff(t_ms)))
        labels = frame_labels(
            t_ms,
            intervals[
                (intervals["subject_id"] == subject_id)
                & (intervals["session_id"] == session_id)
            ],
        )
        found = closure_episodes(
            stream["ear"].to_numpy() / calibration["ear_baseline"],
            fps,
            closed_threshold,
        )
        found["label"] = labels[found["start"].to_numpy()]
        found["group"] = group
        episodes.append(found)
        for label in (0, 1):
            hours[group, label] = (
                hours.get((group, label), 0.0)
                + float((labels == label).sum()) / fps / 3600
            )

    all_episodes = pd.concat(episodes, ignore_index=True)
    tables = []
    for group in ("train+val", "test"):
        mine = all_episodes[all_episodes["group"] == group]
        table = threshold_table(
            mine,
            {label: hours.get((group, label), 0.0) for label in (0, 1)},
            args.thresholds,
        )
        table.insert(0, "group", group)
        table["alert_hours"] = hours.get((group, 0), 0.0)
        table["drowsy_hours"] = hours.get((group, 1), 0.0)
        tables.append(table)
        alert = mine[mine["label"] == 0]["duration_s"]
        logger.info(
            "%s: %.2f h alert, %.2f h drowsy footage; longest closure while alert "
            "%.2f s",
            group,
            hours.get((group, 0), 0.0),
            hours.get((group, 1), 0.0),
            alert.max() if len(alert) else float("nan"),
        )
    report = pd.concat(tables, ignore_index=True)
    out = resolve_path(require(config, "paths.reports_dir")) / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    path = out / "eye_closure_thresholds.csv"
    report.to_csv(path, index=False)
    print(report.round(2).to_string(index=False))
    logger.info("Wrote %s", path)
    return path


if __name__ == "__main__":
    main()
