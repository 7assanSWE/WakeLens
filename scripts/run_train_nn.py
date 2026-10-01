"""Train the temporal neural network and compare it with the ladder (Phase 7).

Uses the same windows, the same frozen subject split (leakage gate first),
the same validation windows and ``full_report`` as run_train.py, so the
comparison is apples to apples. Then:

- appends/replaces the ``temporal_cnn`` row in baseline_comparison.csv;
- saves the PyTorch weights (``<models_dir>/<dataset>/temporal_cnn.pt``) and
  the INT8 numpy export (``<exported_dir>/<dataset>/temporal_cnn.npz``), and
  records its quantization check in quantization_check.csv;
- writes ``<reports_dir>/<dataset>/model_decision.md``: the network is
  promoted only if it beats the best classical rung on
  ``models.selection_metric`` by ``models.temporal_nn.promotion_margin``.

Usage:
    python scripts/run_train_nn.py [--dataset nthu_ddd] [--config PATH]
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from drowsiness.config import load_config, require, resolve_path
from drowsiness.datasets.split import assign_splits, load_split, split_path
from drowsiness.embedded.check import quantization_check
from drowsiness.embedded.export import (
    exported_model_path,
    file_sha256,
    quantization_check_path,
)
from drowsiness.embedded.sequence_export import (
    ExportedSequenceModel,
    save_sequence_export,
)
from drowsiness.evaluation.metrics import full_report
from drowsiness.models.ladder import LADDER, trainable_windows
from drowsiness.models.sequences import load_session_channels, window_sequences
from drowsiness.models.temporal_nn import TemporalClassifier

logger = logging.getLogger("run_train_nn")
NAME = "temporal_cnn"


class _Scores:
    """Adapter so quantization_check can compare sequence models."""

    def __init__(self, predict: Any) -> None:  # noqa: ANN401
        self.predict_scores = predict


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="nthu_ddd", help="Dataset name")
    parser.add_argument("--config", type=Path, help="Config YAML")
    return parser.parse_args(argv)


def replace_row(path: Path, row: dict[str, Any]) -> pd.DataFrame:
    """Replace this model's row in a per-model CSV (or add it) and write it."""
    table = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    if "model" in table.columns:
        table = table[table["model"] != row["model"]]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table.to_csv(path, index=False)
    return table


def decision_markdown(
    comparison: pd.DataFrame, metric: str, margin: float, promoted: bool
) -> str:
    """The Phase 7 model decision, with the numbers it rests on."""
    classical = comparison[comparison["model"] != NAME]
    best = classical.sort_values([metric, "rung"], ascending=[False, True]).iloc[0]
    nn = comparison[comparison["model"] == NAME].iloc[0]
    columns = ["accuracy", "recall", "specificity", "f1", "roc_auc", "pr_auc"]
    lines = [
        "# Model decision (Phase 7)",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M}. Rule: promote the temporal "
        f"network only if its validation {metric} beats the best classical rung by "
        f"at least {margin:.3f}.",
        "",
        "| Model | " + " | ".join(columns) + " |",
        "| --- | " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in (best, nn):
        values = " | ".join(f"{row[c]:.3f}" for c in columns)
        lines.append(f"| {row['model']} | {values} |")
    difference = nn[metric] - best[metric]
    verdict = "PROMOTED" if promoted else "NOT promoted"
    lines += [
        "",
        f"**Decision: the temporal network is {verdict}.** Its validation {metric} is "
        f"{nn[metric]:.3f} vs {best[metric]:.3f} for {best['model']} "
        f"(difference {difference:+.3f}, required +{margin:.3f}).",
        "",
        f"Validation set: {int(nn['n_val'])} windows from {int(nn['val_subjects'])} "
        f"subject(s), {int(nn['positives'])} drowsy. With so few subjects and alert "
        "windows every number here is uncertain; revisit the decision with more "
        "data.",
        "",
    ]
    if promoted:
        lines.append(
            f"The device may run `{NAME}` (INT8 export, if its quantization check "
            "passes); `run_device.py --model temporal_cnn`."
        )
    else:
        lines.append(
            f"The device keeps the best classical rung ({best['model']}); the network "
            "is marked non-deployable in baseline_comparison.csv."
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> Path:
    """Train, compare, export and decide; return the decision file path."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    nn_cfg = require(config, "models.temporal_nn")
    seed = require(config, "seed")
    metric = require(config, "models.selection_metric")
    threshold = require(config, "evaluation.threshold")
    dataset_dir = resolve_path(require(config, "paths.processed_dir")) / args.dataset
    reports = resolve_path(require(config, "paths.reports_dir")) / args.dataset
    comparison_path = reports / "baseline_comparison.csv"
    if not comparison_path.is_file():
        raise FileNotFoundError(f"{comparison_path} not found; run run_train.py first")

    # Same frozen split and leakage gate as run_train.py.
    split_file = split_path(config, args.dataset)
    windows = assign_splits(
        pd.read_parquet(dataset_dir / "windows.parquet"), load_split(split_file)
    )
    train, val = trainable_windows(windows, "train"), trainable_windows(windows, "val")
    channels = load_session_channels(dataset_dir, pd.concat([train, val]))
    X_train = window_sequences(train, channels, nn_cfg["sample_hz"])  # noqa: N806
    X_val = window_sequences(val, channels, nn_cfg["sample_hz"])  # noqa: N806
    y_train = train["label"].astype(int).to_numpy()
    y_val = val["label"].astype(int).to_numpy()
    logger.info(
        "Sequences: train %s, val %s (steps x channels per window)",
        X_train.shape,
        X_val.shape,
    )

    model = TemporalClassifier(
        width=nn_cfg["width"],
        dropout=nn_cfg["dropout"],
        epochs=nn_cfg["epochs"],
        patience=nn_cfg["patience"],
        lr=nn_cfg["lr"],
        weight_decay=nn_cfg["weight_decay"],
        batch_size=nn_cfg["batch_size"],
        seed=seed,
    ).fit(X_train, y_train, X_val, y_val)
    scores = model.predict_sequences(X_val)
    report = full_report(y_val, scores, threshold)
    pd.DataFrame(model.history).to_csv(reports / f"{NAME}_history.csv", index=False)

    classical = pd.read_csv(comparison_path)
    classical = classical[classical["model"] != NAME]
    best_value = classical[metric].max()
    promoted = bool(report[metric] >= best_value + nn_cfg["promotion_margin"])
    comparison = replace_row(
        comparison_path,
        {
            "rung": len(LADDER),
            "model": NAME,
            "deployable": promoted,
            "params": json.dumps(model.params(), sort_keys=True),
            "n_train": len(train),
            "n_val": len(val),
            "train_subjects": train["subject_id"].nunique(),
            "val_subjects": val["subject_id"].nunique(),
            **report,
            "seed": seed,
            "split_file": split_file.name,
        },
    )

    models_dir = resolve_path(require(config, "paths.models_dir")) / args.dataset
    models_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"arrays": model.export_arrays(), "params": model.params()},
        models_dir / f"{NAME}.pt",
    )
    export = save_sequence_export(
        model.export_arrays(),
        exported_model_path(config, args.dataset, NAME),
        name=NAME,
        sample_hz=nn_cfg["sample_hz"],
        dtype=nn_cfg["export_dtype"],
    )
    exported = ExportedSequenceModel.load(export)
    check = quantization_check(
        _Scores(model.predict_sequences),
        _Scores(exported.predict_sequences),
        X_val,
        y_val,
        threshold=threshold,
        metrics=require(config, "embedded.check_metrics"),
        max_drop=require(config, "embedded.max_metric_drop"),
    )
    replace_row(
        quantization_check_path(config, args.dataset),
        {
            "model": NAME,
            "dtype": nn_cfg["export_dtype"],
            "export_sha256": file_sha256(export),
            **check,
        },
    )

    decision = reports / "model_decision.md"
    decision.write_text(
        decision_markdown(comparison, metric, nn_cfg["promotion_margin"], promoted),
        encoding="utf-8",
    )
    logger.info(
        "%s: val %s %.3f (best classical %.3f), epoch %s; INT8 export %s "
        "(accuracy delta %+.4f); %s",
        NAME,
        metric,
        report[metric],
        best_value,
        model.best_epoch,
        "passes" if check["passes"] else "FAILS",
        check["accuracy_delta"],
        "PROMOTED" if promoted else "not promoted",
    )
    return decision


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
