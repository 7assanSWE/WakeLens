"""Run and write a full cross-validated evaluation of one windows table.

Shared by ``run_cv.py`` (one dataset) and ``run_experiment.py`` (several
sources pooled or crossed). Writes into one output directory:

- ``cv_predictions.parquet``: every out-of-fold window score;
- ``cv_folds.csv``: per fold and rung, the chosen settings and outer metrics;
- ``cv_summary.csv``: per rung, pooled metrics with subject-bootstrap
  intervals and alert-level results;
- ``conditions_<column>.csv``: the chosen rung per condition value, with
  target checks (``lighting`` -> ICS Spec 6 day / Spec 5 night);
- ``coverage.csv`` / ``alerts_sessions.csv``: how much of the data could be
  scored, and what each session's alert replay produced;
- ``vigilance_scores.csv`` (when windows carry a ``vigilance`` tag): how
  often each level, including the unlabeled low-vigilance one, is flagged;
- ``folds_used.json`` and ``cv_meta.json``: what was run, for traceability.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from drowsiness.config import require
from drowsiness.deploy.alert import AlertPolicy
from drowsiness.evaluation.cv_report import (
    alert_metrics,
    choose_rung,
    condition_summary,
    metrics_with_ci,
    rung_summary,
)
from drowsiness.evaluation.episodes import coverage
from drowsiness.models.cv import CVResult, make_subject_folds, run_cv

logger = logging.getLogger(__name__)

# Tags reported per value when present (in addition to the config's
# evaluation.condition_column).
EXTRA_CONDITIONS: tuple[str, ...] = ("glasses", "source", "vigilance")


@dataclass(frozen=True)
class CVOutcome:
    """What :func:`cross_validate` produced."""

    result: CVResult
    summary: pd.DataFrame
    chosen_rung: str
    conditions: dict[str, pd.DataFrame]
    out_dir: Path


def condition_columns(windows: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Condition tags present in ``windows``, the configured one first."""
    wanted = [require(config, "evaluation.condition_column"), *EXTRA_CONDITIONS]
    return [c for i, c in enumerate(wanted) if c in windows and c not in wanted[:i]]


def summary_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Bootstrap settings from ``cv`` and ``seed``."""
    return {
        "n_boot": require(config, "cv.bootstrap_n"),
        "seed": require(config, "seed"),
        "ci": require(config, "cv.ci"),
    }


def write_condition_reports(
    predictions: pd.DataFrame,
    columns: Sequence[str],
    config: dict[str, Any],
    out_dir: Path,
    prefix: str = "conditions",
) -> dict[str, pd.DataFrame]:
    """Write ``<prefix>_<column>.csv`` for every column; return the tables."""
    targets = require(config, "evaluation.targets")
    target_metric = require(config, "evaluation.target_metric")
    primary = require(config, "evaluation.condition_column")
    tables = {}
    for column in columns:
        if column not in predictions or predictions[column].isna().all():
            continue
        table = condition_summary(
            predictions,
            column,
            targets=targets if column == primary else {},
            target_metric=target_metric,
            **summary_settings(config),
        )
        table.to_csv(out_dir / f"{prefix}_{column}.csv", index=False)
        tables[column] = table
    return tables


def cross_validate(
    windows: pd.DataFrame,
    config: dict[str, Any],
    out_dir: Path,
    *,
    rungs: Sequence[str],
    predefined_folds: Mapping[str, Sequence[str]] | None = None,
    description: Mapping[str, Any] | None = None,
) -> CVOutcome:
    """Cross-validate ``rungs`` on ``windows`` and write every report.

    Args:
        windows: Windows table (holdout subjects already removed).
        config: Loaded config.
        out_dir: Where to write (created).
        rungs: Ladder rungs to evaluate.
        predefined_folds: Fixed subject folds (e.g. UTA-RLDD's official ones).
        description: Extra provenance recorded in ``cv_meta.json``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = require(config, "seed")
    folds = make_subject_folds(
        windows,
        require(config, "cv.outer_folds"),
        seed,
        predefined=predefined_folds,
    )
    (out_dir / "folds_used.json").write_text(
        json.dumps(folds, indent=2) + "\n", encoding="utf-8"
    )
    columns = condition_columns(windows, config)
    result = run_cv(windows, config, folds, rungs, columns)
    result.predictions.to_parquet(out_dir / "cv_predictions.parquet", index=False)
    result.folds.to_csv(out_dir / "cv_folds.csv", index=False)

    policy = AlertPolicy.from_config(config)
    step_s = require(config, "windowing.step_s")
    summary = rung_summary(
        result.predictions, policy=policy, step_s=step_s, **summary_settings(config)
    )
    summary.to_csv(out_dir / "cv_summary.csv", index=False)
    chosen = choose_rung(summary, require(config, "models.selection_metric"))
    chosen_predictions = result.predictions[result.predictions["rung"] == chosen]
    conditions = write_condition_reports(chosen_predictions, columns, config, out_dir)

    if "vigilance" in chosen_predictions:
        # Low-vigilance windows (UTA-RLDD level 5) have no binary label; how
        # often they are flagged is reported on its own, never as accuracy.
        chosen_predictions.groupby("vigilance").agg(
            windows=("score", "size"),
            mean_score=("score", "mean"),
            predicted_drowsy=("pred", "mean"),
        ).reset_index().to_csv(out_dir / "vigilance_scores.csv", index=False)
    sessions, _ = alert_metrics(chosen_predictions, policy, step_s)
    sessions.to_csv(out_dir / "alerts_sessions.csv", index=False)
    coverage_table = pd.concat(
        [coverage(windows).assign(condition_column="all", value="all")]
        + [
            coverage(windows, by=c)
            .rename(columns={c: "value"})
            .assign(condition_column=c)
            for c in columns
        ],
        ignore_index=True,
    )
    coverage_table[
        ["condition_column", "value", "label", "windows", "usable", "coverage"]
    ].to_csv(out_dir / "coverage.csv", index=False)

    meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": seed,
        "rungs": list(rungs),
        "chosen_rung": chosen,
        "selection_metric": require(config, "models.selection_metric"),
        "folds": {k: len(v) for k, v in folds.items()},
        "subjects": int(windows["subject_id"].nunique()),
        "windows": len(windows),
        "cv": require(config, "cv"),
        "window_s": require(config, "windowing.window_s"),
        "step_s": step_s,
        "note": (
            "The chosen rung is picked by its cross-validated score, which "
            "makes that score mildly optimistic; confirm on a holdout or on "
            "fresh deployment-camera subjects."
        ),
        **(dict(description) if description else {}),
    }
    (out_dir / "cv_meta.json").write_text(
        json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8"
    )
    best = summary[summary["rung"] == chosen].iloc[0]
    logger.info(
        "Chosen %s: balanced accuracy %.3f [%.3f, %.3f], accuracy %.3f, "
        "recall %.3f, %d subjects",
        chosen,
        best["balanced_accuracy"],
        best["balanced_accuracy_lo"],
        best["balanced_accuracy_hi"],
        best["accuracy"],
        best["recall"],
        best["subjects"],
    )
    return CVOutcome(result, summary, chosen, conditions, out_dir)


def holdout_report(
    predictions: pd.DataFrame, config: dict[str, Any], out_dir: Path, name: str
) -> pd.DataFrame:
    """Write ``<name>_report.csv`` (overall) and per-condition reports.

    ``predictions`` are a final model's scores on subjects it never saw
    (a holdout partition, or another dataset in a transfer test).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    policy = AlertPolicy.from_config(config)
    step_s = require(config, "windowing.step_s")
    _, alerts = alert_metrics(predictions, policy, step_s)
    overall = pd.DataFrame(
        [
            {
                **metrics_with_ci(predictions, **summary_settings(config)),
                **{f"alert_{k}": v for k, v in alerts.items()},
            }
        ]
    )
    overall.to_csv(out_dir / f"{name}_report.csv", index=False)
    write_condition_reports(
        predictions,
        condition_columns(predictions, config),
        config,
        out_dir,
        prefix=f"{name}_conditions",
    )
    return overall
