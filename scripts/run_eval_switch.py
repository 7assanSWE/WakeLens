"""Compare one general model with a brightness switch between two models.

Needs the day and night datasets trained separately and combined
(``combine_datasets.py`` then ``run_train.py``). On the combined windows
(same people per split as each dataset alone) it scores:

- ``shipped``: the day dataset's selected model alone;
- ``general``: the combined dataset's selected model;
- ``switch``: the day model on bright windows, the night model on dark ones,
  with the brightness cut fitted on training windows only.

Brightness is the mean gray level of every ``--step``-th frame, averaged over
the window; it is measured once and cached next to the combined windows.
Writes ``<reports_dir>/<combined>/switch_report.csv`` (per split and
dataset/lighting subset) and ``night_per_subject.csv`` (the night model's
accuracy per person on the night dataset's night windows).

Usage:
    python scripts/run_eval_switch.py [--day nthu_ddd] [--night drozy]
        [--combined combined] [--step 15] [--config PATH]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from drowsiness.config import load_config, require, resolve_path
from drowsiness.datasets.combine import SOURCE_COLUMN, prefixed
from drowsiness.datasets.split import assign_splits, load_split, split_path
from drowsiness.evaluation.metrics import full_report
from drowsiness.evaluation.switch import (
    fit_switch_cut,
    images_brightness,
    switch_scores,
    video_brightness,
    window_brightness,
)
from drowsiness.models.base import MODEL_FEATURES
from drowsiness.models.ladder import load_trained_model

logger = logging.getLogger("run_eval_switch")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--day", default="nthu_ddd", help="Day dataset")
    parser.add_argument("--night", default="drozy", help="Night dataset")
    parser.add_argument("--combined", default="combined", help="Both, combined")
    parser.add_argument("--step", type=int, default=15, help="Sample every Nth frame")
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def session_samples(
    entry: dict[str, Any], row: Any, step: int  # noqa: ANN401
) -> pd.DataFrame:
    """``frame``/``gray`` samples for one manifest row (video or frame list)."""
    if "video" in row._fields:
        path = resolve_path(entry["videos_dir"]) / row.video
        return video_brightness(path, step)[0]
    root, frames_dir = resolve_path(entry["root"]), resolve_path(entry["frames_dir"])
    names = (root / row.list).read_text(encoding="utf-8").split()
    return images_brightness([frames_dir / name for name in names], step)


def measure_brightness(
    config: dict[str, Any], datasets: list[str], step: int
) -> pd.DataFrame:
    """Sampled-frame brightness for every session, with prefixed subject IDs."""
    rows = []
    for dataset in datasets:
        entry = require(config, f"datasets.{dataset}")
        manifest = pd.read_csv(
            resolve_path(entry["root"]) / "sequences.csv",
            dtype={"subject_id": str, "session_id": str},
        )
        for row in manifest.itertuples(index=False):
            subject = prefixed(dataset, row.subject_id)
            rows.append(
                session_samples(entry, row, step).assign(
                    subject_id=subject, session_id=row.session_id
                )
            )
            logger.info("brightness: %s/%s", subject, row.session_id)
    return pd.concat(rows, ignore_index=True)


def main(argv: list[str] | None = None) -> Path:
    """Run the comparison and return the report path."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    threshold = require(config, "evaluation.threshold")
    processed = resolve_path(require(config, "paths.processed_dir")) / args.combined
    reports = resolve_path(require(config, "paths.reports_dir")) / args.combined

    windows = assign_splits(
        pd.read_parquet(processed / "windows.parquet"),
        load_split(split_path(config, args.combined)),
    )
    windows = windows[windows["usable"] & windows["label"].notna()].copy()
    # Keyed by inputs and step; re-measured if it misses any window's session.
    cache = processed / f"brightness_{args.day}_{args.night}_step{args.step}.parquet"
    samples = pd.read_parquet(cache) if cache.is_file() else None
    sessions = set(zip(windows["subject_id"], windows["session_id"], strict=True))
    if samples is None or not sessions <= set(
        zip(samples["subject_id"], samples["session_id"], strict=True)
    ):
        samples = measure_brightness(config, [args.day, args.night], args.step)
        samples.to_parquet(cache, index=False)  # only once every session measured
    windows["brightness"] = window_brightness(samples, windows)

    train = windows[windows["split"] == "train"]
    cut = fit_switch_cut(train["brightness"], train[SOURCE_COLUMN] == args.night)
    logger.info("Switch: night model below brightness %.1f (fitted on train)", cut)

    day_name, day = load_trained_model(config, args.day)
    night_name, night = load_trained_model(config, args.night)
    general_name, general = load_trained_model(config, args.combined)
    X = windows[list(MODEL_FEATURES)]
    day_scores = day.predict_scores(X)
    scores = {
        f"shipped ({day_name})": day_scores,
        f"general ({general_name})": general.predict_scores(X),
        f"switch ({day_name} / {night_name})": switch_scores(
            day_scores, night.predict_scores(X), windows["brightness"], cut
        ),
    }
    for approach, score in scores.items():
        windows[approach] = score
    windows["night_route"] = windows["brightness"] < cut

    rows = []
    for (split, subset), part in windows.groupby(["split", "source_lighting"]):
        y = part["label"].astype(int).to_numpy()
        for approach in scores:
            report = full_report(y, part[approach].to_numpy(), threshold)
            rows.append(
                {
                    "split": split,
                    "subset": subset,
                    "approach": approach,
                    "subjects": part["subject_id"].nunique(),
                    "routed_to_night": float(part["night_route"].mean()),
                    "switch_cut": cut,
                    **report,
                }
            )
    reports.mkdir(parents=True, exist_ok=True)
    report_path = reports / "switch_report.csv"
    pd.DataFrame(rows).to_csv(report_path, index=False)

    night_part = windows[windows["source_lighting"] == f"{args.night}_night"]
    correct = (night.predict_scores(night_part[list(MODEL_FEATURES)]) >= threshold) == (
        night_part["label"].astype(bool)
    )
    per_subject = (
        night_part.assign(correct=correct)
        .groupby(["split", "subject_id"])
        .agg(
            accuracy=("correct", "mean"),
            windows=("correct", "size"),
            drowsy_rate=("label", "mean"),
        )
        .reset_index()
    )
    per_subject.to_csv(reports / "night_per_subject.csv", index=False)

    for row in rows:
        if row["split"] == "test":
            logger.info(
                "test %-14s %-45s accuracy %.3f",
                row["subset"],
                row["approach"],
                row["accuracy"],
            )
    logger.info(
        "Night model: %d of %d people at accuracy >= 0.70",
        int((per_subject["accuracy"] >= 0.7).sum()),
        len(per_subject),
    )
    logger.info("Wrote %s and night_per_subject.csv", report_path)
    return report_path


if __name__ == "__main__":
    main()
