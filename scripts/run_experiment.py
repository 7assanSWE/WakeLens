"""Run one predefined training experiment (configs/experiments/*.yaml).

An experiment names its ``train`` and ``test`` datasets (and optional
``config_overrides``). Each dataset's holdout subjects
(``datasets.<name>.holdout``) are set aside first.

- **Same train and test datasets** - nested subject-grouped CV on their pool
  (see run_cv.py), then the chosen rung is refit on every CV subject and
  scored once on the holdout subjects.
- **Different datasets** (a transfer test) - every rung is fit on all of the
  training data with settings chosen by inner CV; the rung is chosen by its
  inner (training-only) score and scored once on every test subject.

Writes ``<reports_dir>/experiments/<name>/`` and adds or replaces the run's
row in ``<reports_dir>/experiments/summary.csv``, the table to compare
runs A-E on: did more or different data help on people the model never saw?

Usage:
    python scripts/run_experiment.py configs/experiments/C_uta_rldd.yaml
        [--config PATH]
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from drowsiness.config import load_config, require, resolve_path
from drowsiness.datasets.pooling import (
    dataset_folds,
    load_windows,
    merge_folds,
    pool_windows,
)
from drowsiness.evaluation.cv_report import rung_summary
from drowsiness.evaluation.cv_run import (
    condition_columns,
    cross_validate,
    holdout_report,
    summary_settings,
)
from drowsiness.evaluation.episodes import WindowAlertPolicy
from drowsiness.models.cv import fit_final, predict_table, split_holdout

logger = logging.getLogger("run_experiment")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path, help="Experiment YAML")
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def deep_merge(base: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of ``base`` with ``overrides`` merged in, recursively."""
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_experiment(path: Path) -> dict[str, Any]:
    """Read and validate an experiment file.

    Raises:
        ValueError: On a missing ``name``, ``train`` or ``test``.
    """
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in ("name", "train", "test") if not spec.get(k)]
    if missing:
        raise ValueError(f"{path} is missing {missing}")
    return spec


def gather(
    config: dict[str, Any], datasets: Sequence[str]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]] | None]:
    """Windows of ``datasets`` (pooled if several), their holdout, merged folds."""
    kept, held, folds = {}, {}, []
    for name in datasets:
        entry = config["datasets"].get(name, {})
        kept[name], held[name] = split_holdout(
            load_windows(config, name), entry.get("holdout")
        )
        if fold_map := dataset_folds(config, name):
            folds.append(fold_map)
    if len(datasets) == 1:
        (name,) = datasets
        return kept[name], held[name], folds[0] if folds else None
    held = {k: v for k, v in held.items() if not v.empty}
    return (
        pool_windows(kept),
        pool_windows(held) if held else pd.DataFrame(),
        merge_folds(folds) if folds else None,
    )


def summary_row(
    spec: Mapping[str, Any], mode: str, rung: str, report: Mapping[str, Any]
) -> dict[str, Any]:
    """The experiment's line in ``summary.csv``."""
    keys = (
        "subjects",
        "n",
        "accuracy",
        "accuracy_lo",
        "accuracy_hi",
        "balanced_accuracy",
        "balanced_accuracy_lo",
        "balanced_accuracy_hi",
        "recall",
        "specificity",
        "macro_f1",
        "roc_auc",
        "alert_false_alerts_per_hour",
        "alert_session_detection_rate",
        "alert_median_delay_s",
    )
    return {
        "experiment": spec["name"],
        "mode": mode,
        "train": "+".join(spec["train"]),
        "test": "+".join(spec["test"]),
        "rung": rung,
        **{k: report.get(k) for k in keys},
    }


def condition_values(out_dir: Path, prefix: str, column: str) -> dict[str, Any]:
    """``<column>_<value>_accuracy`` (+ CI low) from a condition report."""
    path = out_dir / f"{prefix}_{column}.csv"
    if not path.is_file():
        return {}
    table = pd.read_csv(path)
    out = {}
    for row in table.itertuples(index=False):
        out[f"{column}_{row.condition}_accuracy"] = row.accuracy
        out[f"{column}_{row.condition}_accuracy_lo"] = row.accuracy_lo
        out[f"{column}_{row.condition}_subjects"] = row.subjects
    return out


def run_cross_validation(
    spec: Mapping[str, Any], config: dict[str, Any], out_dir: Path
) -> dict[str, Any]:
    """Same train and test datasets: CV, then the holdout."""
    windows, holdout, folds = gather(config, spec["train"])
    outcome = cross_validate(
        windows,
        config,
        out_dir,
        rungs=require(config, "cv.rungs"),
        predefined_folds=folds,
        description={"experiment": dict(spec)},
    )
    best = outcome.summary.set_index("rung").loc[outcome.chosen_rung].to_dict()
    row = summary_row(spec, "cross_validation", outcome.chosen_rung, best)
    row.update(
        condition_values(
            out_dir, "conditions", require(config, "evaluation.condition_column")
        )
    )
    if not holdout.empty:
        model, choice = fit_final(windows, config, outcome.chosen_rung)
        predictions = predict_table(
            model,
            holdout,
            rung=outcome.chosen_rung,
            threshold=choice.threshold,
            condition_columns=condition_columns(holdout, config),
            fold="holdout",
        )
        predictions.to_parquet(out_dir / "holdout_predictions.parquet", index=False)
        report = holdout_report(predictions, config, out_dir, "holdout")
        row["holdout_accuracy"] = report.iloc[0]["accuracy"]
        row["holdout_balanced_accuracy"] = report.iloc[0]["balanced_accuracy"]
        row["holdout_subjects"] = report.iloc[0]["subjects"]
    return row


def run_transfer(
    spec: Mapping[str, Any], config: dict[str, Any], out_dir: Path
) -> dict[str, Any]:
    """Different datasets: fit on ``train``, score once on ``test``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train, _, _ = gather(config, spec["train"])
    test, _, _ = gather(config, spec["test"])
    overlap = set(train["subject_id"].astype(str)) & set(test["subject_id"].astype(str))
    if overlap:
        raise ValueError(f"Train and test share subjects: {sorted(overlap)[:5]}")
    columns = condition_columns(test, config)
    tables, choices = [], {}
    for rung in require(config, "cv.rungs"):
        model, choice = fit_final(train, config, rung)
        choices[rung] = choice
        tables.append(
            predict_table(
                model,
                test,
                rung=rung,
                threshold=choice.threshold,
                condition_columns=columns,
                fold="transfer",
            )
        )
    predictions = pd.concat(tables, ignore_index=True)
    predictions.to_parquet(out_dir / "transfer_predictions.parquet", index=False)
    rung_summary(
        predictions,
        policy=WindowAlertPolicy.from_config(config),
        step_s=require(config, "windowing.step_s"),
        **summary_settings(config),
    ).to_csv(out_dir / "transfer_summary.csv", index=False)
    # Chosen on training data only (inner CV score), never on the test set.
    chosen = max(
        (r for r in choices if r != "majority_class"),
        key=lambda r: choices[r].inner_score,
    )
    report = holdout_report(
        predictions[predictions["rung"] == chosen], config, out_dir, "transfer"
    )
    (out_dir / "transfer_meta.json").write_text(
        json.dumps(
            {
                "experiment": dict(spec),
                "chosen_rung": chosen,
                "choices": {
                    r: {
                        "params": c.params,
                        "threshold": c.threshold,
                        "inner_score": c.inner_score,
                    }
                    for r, c in choices.items()
                },
                "train_subjects": int(train["subject_id"].nunique()),
                "test_subjects": int(test["subject_id"].nunique()),
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    row = summary_row(spec, "transfer", chosen, report.iloc[0].to_dict())
    row.update(
        condition_values(
            out_dir,
            "transfer_conditions",
            require(config, "evaluation.condition_column"),
        )
    )
    return row


def append_summary(path: Path, row: Mapping[str, Any]) -> None:
    """Add ``row`` to ``summary.csv``, replacing the same experiment's old row."""
    table = pd.DataFrame([row])
    if path.is_file():
        old = pd.read_csv(path)
        table = pd.concat(
            [old[old["experiment"] != row["experiment"]], table], ignore_index=True
        )
    table.to_csv(path, index=False)


def main(argv: list[str] | None = None) -> Path:
    """Run the experiment and return its report directory."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    spec = load_experiment(args.experiment)
    config = deep_merge(load_config(args.config), spec.get("config_overrides") or {})
    root = resolve_path(require(config, "paths.reports_dir")) / "experiments"
    out_dir = root / spec["name"]
    same = sorted(spec["train"]) == sorted(spec["test"])
    if not same and set(spec["train"]) & set(spec["test"]):
        raise ValueError("A transfer test needs disjoint train and test datasets")
    row = (run_cross_validation if same else run_transfer)(spec, config, out_dir)
    append_summary(root / "summary.csv", row)
    logger.info(
        "%s (%s, %s): accuracy %.3f [%.3f, %.3f], balanced %.3f, %s subjects",
        spec["name"],
        row["mode"],
        row["rung"],
        row["accuracy"],
        row["accuracy_lo"],
        row["accuracy_hi"],
        row["balanced_accuracy"],
        row["subjects"],
    )
    return out_dir


if __name__ == "__main__":
    main()
