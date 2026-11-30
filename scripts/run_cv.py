"""Cross-validated training and evaluation of the model ladder on one dataset.

Replaces the single train/val/test split of run_train.py for datasets with
enough people (UTA-RLDD, the original NTHU-DDD videos, their pool):

1. load ``<processed_dir>/<dataset>/windows.parquet``;
2. set the holdout subjects aside (``datasets.<name>.holdout``, e.g. the
   official NTHU-DDD evaluation partition): they are only scored at the end;
3. subject-grouped nested CV of every ``cv.rungs`` rung over the dataset's
   folds (``datasets.<name>.folds_path``, or ``folds.json`` in the processed
   folder, or a seeded assignment) - see :mod:`drowsiness.models.cv`;
4. write the reports to ``<reports_dir>/<dataset>/cv/`` (see
   :mod:`drowsiness.evaluation.cv_run`);
5. refit every ladder rung on all cross-validation subjects with settings
   chosen by inner CV, save them to ``<models_dir>/<dataset>/`` and write
   ``<reports_dir>/<dataset>/baseline_comparison.csv`` (cross-validated
   metrics, so run_export.py / run_device.py pick the same best rung) and
   ``cv/final_model.json`` (the chosen rung's tuned decision threshold);
6. score the holdout subjects with the final chosen model.

Usage:
    python scripts/run_cv.py --dataset NAME [--rungs R ...] [--no-final]
        [--config PATH]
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
from drowsiness.datasets.pooling import dataset_folds, load_windows
from drowsiness.evaluation.cv_run import (
    condition_columns,
    cross_validate,
    holdout_report,
)
from drowsiness.models.cv import fit_final, predict_table, split_holdout
from drowsiness.models.ladder import LADDER

logger = logging.getLogger("run_cv")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, help="Dataset name")
    parser.add_argument("--rungs", nargs="+", help="Rungs (default: cv.rungs)")
    parser.add_argument(
        "--no-final",
        action="store_true",
        help="Skip refitting and saving the final models",
    )
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def save_final_models(
    windows: pd.DataFrame,
    config: dict[str, Any],
    dataset: str,
    summary: pd.DataFrame,
    chosen: str,
) -> dict[str, Any]:
    """Refit every ladder rung on ``windows``; write models and comparison.

    Returns:
        The chosen rung's final settings (``final_model.json`` content).
    """
    models_dir = resolve_path(require(config, "paths.models_dir")) / dataset
    models_dir.mkdir(parents=True, exist_ok=True)
    reports = resolve_path(require(config, "paths.reports_dir")) / dataset
    by_rung = summary.set_index("rung")
    rows, final = [], {}
    for index, rung in enumerate(LADDER):
        model, choice = fit_final(windows, config, rung)
        joblib.dump(model, models_dir / f"{rung}.joblib")
        cv_row = by_rung.loc[rung].to_dict() if rung in by_rung.index else {}
        rows.append(
            {
                "rung": index,
                "model": rung,
                "deployable": rung in by_rung.index,
                "params": json.dumps(choice.params, sort_keys=True),
                "evaluation": "cross_validation",
                **cv_row,
                "threshold": choice.threshold,
                "seed": require(config, "seed"),
            }
        )
        if rung == chosen:
            final = {
                "dataset": dataset,
                "rung": rung,
                "params": choice.params,
                "threshold": choice.threshold,
                "inner_score": choice.inner_score,
                "subjects": int(windows["subject_id"].nunique()),
            }
        logger.info(
            "Final %-20s threshold %.3f %s", rung, choice.threshold, choice.params
        )
    pd.DataFrame(rows).to_csv(reports / "baseline_comparison.csv", index=False)
    return final


def main(argv: list[str] | None = None) -> Path:
    """Run the cross-validation; return the report directory.

    Raises:
        FileNotFoundError: If the windows table is missing.
        LeakageError: If a subject could reach two folds.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    windows = load_windows(config, args.dataset)
    entry = config["datasets"].get(args.dataset, {})
    cv_windows, holdout = split_holdout(windows, entry.get("holdout"))
    logger.info(
        "%d subjects for cross-validation, %d held out (%s)",
        cv_windows["subject_id"].nunique(),
        holdout["subject_id"].nunique(),
        entry.get("holdout"),
    )
    out_dir = resolve_path(require(config, "paths.reports_dir")) / args.dataset / "cv"
    rungs = args.rungs or require(config, "cv.rungs")
    outcome = cross_validate(
        cv_windows,
        config,
        out_dir,
        rungs=rungs,
        predefined_folds=dataset_folds(config, args.dataset),
        description={"dataset": args.dataset, "holdout": entry.get("holdout")},
    )
    if args.no_final:
        return out_dir

    final = save_final_models(
        cv_windows, config, args.dataset, outcome.summary, outcome.chosen_rung
    )
    if not holdout.empty:
        model = joblib.load(
            resolve_path(require(config, "paths.models_dir"))
            / args.dataset
            / f"{final['rung']}.joblib"
        )
        predictions = predict_table(
            model,
            holdout,
            rung=final["rung"],
            threshold=final["threshold"],
            condition_columns=condition_columns(holdout, config),
            fold="holdout",
        )
        predictions.to_parquet(out_dir / "holdout_predictions.parquet", index=False)
        report = holdout_report(predictions, config, out_dir, "holdout")
        final["holdout"] = report.iloc[0].to_dict()
    (out_dir / "final_model.json").write_text(
        json.dumps(final, indent=2, default=float) + "\n", encoding="utf-8"
    )
    logger.info(
        "Tuned threshold %.3f (evaluation.window_alert.score_threshold; rung %s); "
        "reports in %s",
        final["threshold"],
        final["rung"],
        out_dir,
    )
    return out_dir


if __name__ == "__main__":
    main()
