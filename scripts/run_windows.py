"""Build the windowed, labeled training table for a dataset.

For every ``<processed_dir>/<dataset>/<subject>/<session>.features.parquet``:
calibrate on the first ``calibration.duration_s`` seconds of the session, or
of its reference session if ``calibration.csv`` maps one (sessions whose
calibration is rejected are skipped and reported), normalize, attach frame
labels and session condition tags, and cut windows (after the calibration
period when a session calibrates on itself, from the start otherwise).
Writes ``<processed_dir>/<dataset>/windows.parquet`` and a
``windows.meta.json`` report.

Usage:
    python scripts/run_windows.py --dataset NAME [--labels CSV] [--sessions CSV]
        [--config PATH] [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from drowsiness.calibration.baseline import (
    CalibrationResult,
    calibrate_stream,
    find_calibration_window,
    normalize_stream,
)
from drowsiness.config import load_config, require, resolve_path
from drowsiness.windowing.labels import (
    SESSION_KEY,
    frame_labels,
    load_calibration_map,
    load_label_intervals,
    load_sessions,
)
from drowsiness.windowing.windows import make_windows, windows_to_table

logger = logging.getLogger("run_windows")

FEATURES_SUFFIX = ".features.parquet"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, help="Dataset name")
    parser.add_argument(
        "--labels", type=Path, help="labels.csv (default: datasets.<name>.labels_path)"
    )
    parser.add_argument(
        "--sessions",
        type=Path,
        help="sessions.csv (default: datasets.<name>.sessions_path, if set)",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        help="calibration.csv (default: datasets.<name>.calibration_path, if set)",
    )
    parser.add_argument(
        "--config", type=Path, help="Config YAML (default: configs/default.yaml)"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing output"
    )
    return parser.parse_args(argv)


def find_feature_tables(dataset_dir: Path) -> list[tuple[str, str, Path]]:
    """Return ``(subject_id, session_id, path)`` for every feature table, sorted."""
    found = []
    for path in sorted(dataset_dir.glob(f"*/*{FEATURES_SUFFIX}")):
        session = path.name.removesuffix(FEATURES_SUFFIX)
        found.append((path.parent.name, session, path))
    return found


def dataset_file(
    config: dict[str, Any], dataset: str, key: str, override: Path | None
) -> Path | None:
    """CLI override, else ``datasets.<dataset>.<key>`` from the config, else None."""
    if override is not None:
        return override
    entry = config["datasets"].get(dataset, {})
    return resolve_path(entry[key]) if entry.get(key) else None


def main(argv: list[str] | None = None) -> Path:
    """Build the windows table for one dataset and return its path.

    Raises:
        FileNotFoundError: If there are no feature tables or no label file.
        FileExistsError: If the output exists and ``--overwrite`` was not given.
        ValueError: If a session is missing from the sessions file.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)

    dataset_dir = resolve_path(require(config, "paths.processed_dir")) / args.dataset
    out_path = dataset_dir / "windows.parquet"
    meta_path = dataset_dir / "windows.meta.json"
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"{out_path} exists; pass --overwrite to replace it")

    tables = find_feature_tables(dataset_dir)
    if not tables:
        raise FileNotFoundError(f"No *{FEATURES_SUFFIX} files under {dataset_dir}")

    labels_path = dataset_file(config, args.dataset, "labels_path", args.labels)
    if labels_path is None:
        raise FileNotFoundError(
            f"No label file: pass --labels or set datasets.{args.dataset}.labels_path"
        )
    intervals = load_label_intervals(labels_path)

    sessions_path = dataset_file(config, args.dataset, "sessions_path", args.sessions)
    if sessions_path is None:
        logger.warning("No sessions file: windows will carry no condition tags")
        sessions = pd.DataFrame(columns=list(SESSION_KEY))
    else:
        sessions = load_sessions(sessions_path)
    condition_columns = [c for c in sessions.columns if c not in SESSION_KEY]

    calibration_path = dataset_file(
        config, args.dataset, "calibration_path", args.calibration
    )
    calibration_map = (
        load_calibration_map(calibration_path) if calibration_path is not None else {}
    )

    calibration = require(config, "calibration")
    closed_threshold = require(config, "features.ear_norm_closed_threshold")
    min_valid = require(config, "windowing.min_valid_fraction")

    checks = {
        "duration_s": calibration["duration_s"],
        "min_valid_fraction": calibration["min_valid_fraction"],
        "max_ear_rel_iqr": calibration["max_ear_rel_iqr"],
        "min_ear_baseline": calibration["min_ear_baseline"],
    }
    # A dataset may fix its enrollment slice (``calibration_search_step_s:
    # null`` = the reference's first seconds) instead of searching the
    # reference for its most stable window.
    dataset_entry = config["datasets"].get(args.dataset, {})
    search_step_s = (
        dataset_entry["calibration_search_step_s"]
        if "calibration_search_step_s" in dataset_entry
        else calibration.get("reference_search_step_s")
    )
    cache: dict[tuple[str, str], tuple[float, CalibrationResult]] = {}

    def calibrate_reference(
        subject_id: str, session_id: str, path: Path
    ) -> tuple[float, CalibrationResult]:
        """Calibrate on a mapped reference recording (searched if configured)."""
        if (subject_id, session_id) not in cache:
            if not path.is_file():
                raise FileNotFoundError(
                    f"Calibration session {subject_id}/{session_id} has no "
                    f"feature table ({path})"
                )
            stream = pd.read_parquet(path)
            cache[(subject_id, session_id)] = (
                find_calibration_window(stream, step_s=search_step_s, **checks)
                if search_step_s
                else (0.0, calibrate_stream(stream, **checks))
            )
        return cache[(subject_id, session_id)]

    all_windows = []
    report: dict[str, Any] = {"sessions": {}}
    for subject_id, session_id, path in tables:
        key = f"{subject_id}/{session_id}"
        stream = pd.read_parquet(path)
        landmark_meta = json.loads(
            path.with_name(f"{session_id}.meta.json").read_text(encoding="utf-8")
        )
        # Mapped sessions calibrate on their reference recording and are
        # windowed from the start, except windows overlapping a reference's
        # own calibration stretch. Unmapped sessions calibrate on (and skip)
        # their own first seconds, as a scripted recording does.
        reference = calibration_map.get((subject_id, session_id))
        excluded_ms: tuple[float, float] | None = None
        if reference is None:
            reference, cal_start_s = session_id, 0.0
            result = calibrate_stream(stream, **checks)
            start_s = calibration["duration_s"]
        else:
            cal_start_s, result = calibrate_reference(
                subject_id, reference, path.with_name(f"{reference}{FEATURES_SUFFIX}")
            )
            start_s = 0.0
            if reference == session_id:
                excluded_ms = (
                    cal_start_s * 1000,
                    (cal_start_s + calibration["duration_s"]) * 1000,
                )
        entry: dict[str, Any] = {
            "calibration_session": reference,
            "calibration_start_s": cal_start_s,
            "calibration": result.to_dict(),
        }
        report["sessions"][key] = entry
        if not result.is_acceptable:
            logger.warning(
                "%s: calibration rejected (%s); session skipped",
                key,
                ", ".join(result.rejection_reasons),
            )
            entry["windows"] = 0
            continue

        stream = normalize_stream(stream, result)
        stream["subject_id"] = subject_id
        stream["session_id"] = session_id

        session_intervals = intervals[
            (intervals["subject_id"] == subject_id)
            & (intervals["session_id"] == session_id)
        ]
        if session_intervals.empty:
            logger.warning("%s: no labels in %s", key, labels_path.name)
        stream["label"] = frame_labels(
            stream["timestamp_ms"].to_numpy(), session_intervals
        )

        if condition_columns:
            tags = sessions[
                (sessions["subject_id"] == subject_id)
                & (sessions["session_id"] == session_id)
            ]
            if tags.empty:
                raise ValueError(f"{key} is missing from {sessions_path}")
            for column in condition_columns:
                stream[column] = tags[column].iloc[0]

        windows = make_windows(
            stream,
            require(config, "windowing.window_s"),
            require(config, "windowing.step_s"),
            fps=landmark_meta["fps"],
            closed_threshold=closed_threshold,
            max_blink_s=require(config, "features.blink_max_s"),
            start_s=start_s,
            condition_columns=condition_columns,
            label_min_fraction=require(config, "windowing.label_min_fraction"),
        )
        if excluded_ms is not None:
            lo, hi = excluded_ms
            windows = [w for w in windows if w.end_ms <= lo or w.start_ms >= hi]
        entry["windows"] = len(windows)
        all_windows.extend(windows)

    table = windows_to_table(all_windows)
    table["usable"] = table["valid_fraction"] >= min_valid
    table.to_parquet(out_path, index=False)

    report.update(
        {
            "dataset": args.dataset,
            "windows": len(table),
            "usable_windows": int(table["usable"].sum()),
            "labeled_windows": int(table["label"].notna().sum()),
            "drowsy_windows": int((table["label"] == 1).sum()),
            "skipped_sessions": [
                k
                for k, v in report["sessions"].items()
                if not v["calibration"]["is_acceptable"]
            ],
            "window_s": require(config, "windowing.window_s"),
            "step_s": require(config, "windowing.step_s"),
            "ear_norm_closed_threshold": closed_threshold,
            "condition_columns": condition_columns,
        }
    )
    meta_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Wrote %d windows (%d usable, %d labeled) from %d/%d sessions to %s",
        report["windows"],
        report["usable_windows"],
        report["labeled_windows"],
        len(tables) - len(report["skipped_sessions"]),
        len(tables),
        out_path,
    )
    return out_path


if __name__ == "__main__":
    main()
