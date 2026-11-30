"""Subject-grouped nested cross-validation for the model ladder.

A single train/val/test split on a handful of people makes every number
depend on who landed in validation and test. Here every subject is scored
exactly once, by a model that never saw them:

1. **Outer folds** partition the subjects (a dataset's official folds when it
   has them, e.g. UTA-RLDD's five; otherwise a seeded assignment stratified
   by ``source``). Subjects matching the dataset's holdout (e.g. NTHU-DDD's
   official evaluation partition) are removed beforehand and kept for a
   single final test.
2. Inside each outer fold, only the training subjects are used to pick
   hyperparameters (inner grouped CV, pooled out-of-fold ``selection_metric``)
   and the decision threshold (on the same inner out-of-fold scores).
3. The rung is refit on all training subjects with those choices and scores
   the outer fold's subjects once.

The pooled out-of-fold predictions then give one honest estimate per rung,
with subject-bootstrap confidence intervals.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from drowsiness.config import require
from drowsiness.datasets.split import LeakageError
from drowsiness.evaluation.metrics import report_from_predictions, threshold_metrics
from drowsiness.models.base import MODEL_FEATURES, WindowClassifier
from drowsiness.models.baselines import (
    EarThresholdBaseline,
    HandTunedRule,
    MajorityClassBaseline,
)
from drowsiness.models.classical import MODEL_FACTORIES
from drowsiness.models.selection import param_grid
from drowsiness.models.weights import sample_weights

logger = logging.getLogger(__name__)

THRESHOLD_OBJECTIVES: tuple[str, ...] = (
    "balanced_accuracy",
    "youden",
    "accuracy",
    "fixed",
)
# Columns copied from the windows table into the predictions table.
PREDICTION_ID_COLUMNS: tuple[str, ...] = (
    "subject_id",
    "session_id",
    "window_index",
    "start_ms",
    "end_ms",
)


@dataclass(frozen=True)
class RungChoice:
    """What the inner CV chose for one rung on one set of training subjects."""

    rung: str
    params: dict[str, Any]
    threshold: float
    inner_score: float


@dataclass(frozen=True)
class CVResult:
    """Outcome of :func:`run_cv`.

    Attributes:
        predictions: One row per scored window of every outer-fold subject:
            IDs, ``label`` (may be NA), condition tags, ``fold``, ``rung``,
            ``score``, ``threshold``, ``pred``.
        folds: One row per (fold, rung): chosen params, threshold, inner
            score, outer metrics.
        assignment: ``{fold: [subjects]}`` actually used.
    """

    predictions: pd.DataFrame
    folds: pd.DataFrame
    assignment: dict[str, list[str]]


def trainable(windows: pd.DataFrame) -> pd.DataFrame:
    """Usable windows with a label."""
    return windows[windows["usable"].astype(bool) & windows["label"].notna()]


def split_holdout(
    windows: pd.DataFrame, holdout: Mapping[str, Any] | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate holdout subjects (any window matching every ``holdout`` tag).

    Returns:
        ``(cv_windows, holdout_windows)``; the holdout is empty without a
        rule or when the tag columns are absent.
    """
    if not holdout or any(c not in windows.columns for c in holdout):
        return windows, windows.iloc[0:0]
    match = np.ones(len(windows), dtype=bool)
    for column, value in holdout.items():
        match &= (windows[column].astype(str) == str(value)).to_numpy()
    subjects = set(windows.loc[match, "subject_id"].astype(str))
    held = windows["subject_id"].astype(str).isin(subjects)
    return windows[~held], windows[held]


def make_subject_folds(
    windows: pd.DataFrame,
    n_folds: int,
    seed: int,
    predefined: Mapping[str, Sequence[str]] | None = None,
    strata_column: str | None = "source",
) -> dict[str, list[str]]:
    """Assign every subject in ``windows`` to exactly one fold.

    Args:
        windows: Windows with ``subject_id`` (and ``strata_column`` if used).
        n_folds: Folds for a seeded assignment; capped at the number of
            subjects (leave-one-subject-out at the cap).
        seed: Seed for the assignment.
        predefined: Fixed folds (``{name: subjects}``); subjects of
            ``windows`` missing from them are dealt round-robin into them,
            and listed subjects without windows are dropped.
        strata_column: Deal subjects of each stratum (e.g. each source)
            evenly across folds; ignored if the column is absent.

    Raises:
        ValueError: If fewer than two subjects or folds result.
    """
    subjects = sorted(windows["subject_id"].astype(str).unique())
    if len(subjects) < 2:
        raise ValueError(f"Cross-validation needs at least 2 subjects, got {subjects}")
    present = set(subjects)
    if predefined:
        folds = {
            str(k): sorted(s for s in v if s in present) for k, v in predefined.items()
        }
        folds = {k: v for k, v in folds.items() if v}
    else:
        folds = {str(i + 1): [] for i in range(min(n_folds, len(subjects)))}

    assigned = {s for v in folds.values() for s in v}
    rest = [s for s in subjects if s not in assigned]
    if strata_column and strata_column in windows.columns:
        stratum = (
            windows.assign(subject_id=windows["subject_id"].astype(str))
            .groupby("subject_id")[strata_column]
            .first()
            .astype(str)
        )
        groups = [sorted(g) for _, g in pd.Series(rest).groupby(stratum[rest].values)]
    else:
        groups = [rest]
    rng = np.random.default_rng(seed)
    names = sorted(folds, key=lambda k: (len(folds[k]), k))
    position = 0
    for group in groups:
        for i in rng.permutation(len(group)):
            folds[names[position % len(names)]].append(group[i])
            position += 1
    folds = {k: sorted(v) for k, v in folds.items() if v}
    if len(folds) < 2:
        raise ValueError(f"Cross-validation needs at least 2 folds, got {folds}")
    return folds


def check_folds(windows: pd.DataFrame, folds: Mapping[str, Sequence[str]]) -> None:
    """Every subject of ``windows`` in exactly one fold.

    Raises:
        LeakageError: Otherwise.
    """
    seen: dict[str, str] = {}
    problems = []
    for fold, subjects in folds.items():
        for s in subjects:
            if s in seen:
                problems.append(f"{s} in folds {seen[s]} and {fold}")
            seen[s] = fold
    missing = sorted(set(windows["subject_id"].astype(str)) - set(seen))
    if missing:
        problems.append(f"subjects in no fold: {missing}")
    if problems:
        raise LeakageError("Fold assignment is invalid: " + "; ".join(problems))


def build_model(
    rung: str, params: Mapping[str, Any], config: dict[str, Any]
) -> WindowClassifier:
    """An unfitted model for a ladder rung.

    Raises:
        ValueError: On an unknown rung.
    """
    if rung == "majority_class":
        return MajorityClassBaseline()
    if rung == "ear_threshold":
        return EarThresholdBaseline()
    if rung == "hand_rule":
        return HandTunedRule.from_config(config)
    if rung in MODEL_FACTORIES:
        return MODEL_FACTORIES[rung](**params, seed=require(config, "seed"))
    raise ValueError(f"Unknown rung {rung!r}")


def rung_grid(rung: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    """Hyperparameter combinations to try for a rung (one empty set if none)."""
    if rung in MODEL_FACTORIES:
        return param_grid(require(config, f"models.{rung}"))
    return [{}]


def fit_model(
    rung: str,
    params: Mapping[str, Any],
    train: pd.DataFrame,
    config: dict[str, Any],
    weighting: str,
) -> WindowClassifier:
    """Build and fit a rung on labeled, usable training windows."""
    model = build_model(rung, params, config)
    return model.fit(
        train[list(MODEL_FEATURES)],
        train["label"].astype(int).to_numpy(),
        sample_weight=sample_weights(train, weighting),
    )


def tune_threshold(
    y: np.ndarray, scores: np.ndarray, objective: str, default: float
) -> float:
    """Decision threshold maximizing ``objective`` on (out-of-fold) scores.

    Candidates are midpoints between distinct scores (at most ~200, by
    quantile); ties go to the candidate closest to ``default``. ``fixed``
    returns ``default``.

    Raises:
        ValueError: On an unknown objective.
    """
    if objective not in THRESHOLD_OBJECTIVES:
        raise ValueError(
            f"Unknown threshold objective {objective!r}; choose {THRESHOLD_OBJECTIVES}"
        )
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    if objective == "fixed" or len(np.unique(y)) < 2:
        return float(default)
    values = np.unique(scores)
    if len(values) > 200:
        values = np.unique(np.quantile(scores, np.linspace(0, 1, 201)))
    candidates = np.concatenate(
        [[values[0] - 1e-9], (values[:-1] + values[1:]) / 2, [values[-1] + 1e-9]]
    )
    best_key: tuple[float, float] | None = None
    best_t = float(default)
    for t in candidates:
        pred = scores >= t
        m = threshold_metrics(
            {
                "tp": int(np.sum(pred & (y == 1))),
                "fp": int(np.sum(pred & (y == 0))),
                "tn": int(np.sum(~pred & (y == 0))),
                "fn": int(np.sum(~pred & (y == 1))),
            }
        )
        value = {
            "balanced_accuracy": m["balanced_accuracy"],
            "youden": m["recall"] + m["specificity"] - 1,
            "accuracy": m["accuracy"],
        }[objective]
        key = (value, -abs(t - default))
        if best_key is None or key > best_key:
            best_key, best_t = key, float(t)
    return best_t


def _ranking_score(y: np.ndarray, scores: np.ndarray, metric: str) -> float:
    report = report_from_predictions(y, scores, (scores >= 0.5).astype(int))
    return float(report[metric])


def choose_rung(
    rung: str,
    train: pd.DataFrame,
    config: dict[str, Any],
    *,
    inner_folds: int,
    weighting: str,
    objective: str,
) -> RungChoice:
    """Pick hyperparameters and threshold for ``rung`` using ``train`` only.

    Inner folds group by subject. A rung without hyperparameters still runs
    the inner CV, to get out-of-fold scores for the threshold.

    Raises:
        ValueError: If the inner selection metric is undefined for every
            combination (e.g. a single class among the training subjects).
    """
    seed = require(config, "seed")
    metric = require(config, "models.selection_metric")
    default = require(config, "evaluation.threshold")
    labeled = trainable(train)
    folds = make_subject_folds(labeled, inner_folds, seed + 1)
    y = labeled["label"].astype(int).to_numpy()
    subjects = labeled["subject_id"].astype(str).to_numpy()

    best: tuple[float, dict[str, Any], np.ndarray] | None = None
    for params in rung_grid(rung, config):
        oof = np.full(len(labeled), np.nan)
        for fold_subjects in folds.values():
            test_mask = np.isin(subjects, fold_subjects)
            fit_part = labeled[~test_mask]
            if fit_part["label"].nunique() < 2:
                continue  # this inner fold cannot train a classifier
            model = fit_model(rung, params, fit_part, config, weighting)
            oof[test_mask] = model.predict_scores(
                labeled.loc[test_mask, list(MODEL_FEATURES)]
            )
        scored = ~np.isnan(oof)
        if scored.sum() == 0 or len(np.unique(y[scored])) < 2:
            continue
        value = _ranking_score(y[scored], oof[scored], metric)
        if np.isnan(value):
            continue
        if best is None or value > best[0]:
            best = (value, params, oof)
    if best is None:
        raise ValueError(
            f"{rung}: inner {metric} undefined for every setting; do the "
            "training subjects cover both classes?"
        )
    value, params, oof = best
    scored = ~np.isnan(oof)
    threshold = tune_threshold(y[scored], oof[scored], objective, default)
    return RungChoice(rung, dict(params), threshold, float(value))


def _cv_settings(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "inner_folds": require(config, "cv.inner_folds"),
        "weighting": require(config, "cv.weighting"),
        "objective": require(config, "cv.threshold_objective"),
    }


def predict_table(
    model: WindowClassifier,
    windows: pd.DataFrame,
    *,
    rung: str,
    threshold: float,
    condition_columns: Sequence[str],
    fold: str,
) -> pd.DataFrame:
    """Score usable windows (labeled or not) into a predictions table."""
    usable = windows[windows["usable"].astype(bool)]
    columns = [c for c in (*PREDICTION_ID_COLUMNS, *condition_columns) if c in usable]
    out = usable[columns].copy()
    out["label"] = usable["label"].astype("Int64")
    out["fold"] = fold
    out["rung"] = rung
    out["score"] = (
        model.predict_scores(usable[list(MODEL_FEATURES)]) if len(usable) else []
    )
    out["threshold"] = threshold
    out["pred"] = (out["score"] >= threshold).astype(int)
    return out.reset_index(drop=True)


def run_cv(
    windows: pd.DataFrame,
    config: dict[str, Any],
    folds: Mapping[str, Sequence[str]],
    rungs: Sequence[str],
    condition_columns: Sequence[str] = (),
) -> CVResult:
    """Nested subject-grouped CV of every rung over ``folds``.

    Args:
        windows: Windows table (holdout subjects already removed).
        config: Loaded config (``seed``, ``models``, ``evaluation``, ``cv``).
        folds: ``{fold: subjects}`` from :func:`make_subject_folds`.
        rungs: Ladder rungs to evaluate.
        condition_columns: Tags copied into the predictions (e.g. lighting).

    Raises:
        LeakageError: If a subject is in no fold or in several.
    """
    check_folds(windows, folds)
    settings = _cv_settings(config)
    subjects = windows["subject_id"].astype(str)
    predictions, rows = [], []
    for fold, test_subjects in folds.items():
        test_mask = subjects.isin(test_subjects)
        train, test = windows[~test_mask], windows[test_mask]
        if set(train["subject_id"].astype(str)) & set(test_subjects):
            raise LeakageError(f"Fold {fold}: test subjects also in training")
        train_labeled = trainable(train)
        for rung in rungs:
            choice = choose_rung(rung, train, config, **settings)
            model = fit_model(
                rung, choice.params, train_labeled, config, settings["weighting"]
            )
            table = predict_table(
                model,
                test,
                rung=rung,
                threshold=choice.threshold,
                condition_columns=condition_columns,
                fold=fold,
            )
            predictions.append(table)
            labeled = table[table["label"].notna()]
            outer = (
                report_from_predictions(
                    labeled["label"].astype(int).to_numpy(),
                    labeled["score"].to_numpy(),
                    labeled["pred"].to_numpy(),
                )
                if len(labeled)
                else {}
            )
            rows.append(
                {
                    "fold": fold,
                    "rung": rung,
                    "params": json.dumps(choice.params, sort_keys=True),
                    "threshold": choice.threshold,
                    "inner_score": choice.inner_score,
                    "train_subjects": train_labeled["subject_id"].nunique(),
                    "test_subjects": len(test_subjects),
                    **outer,
                }
            )
            logger.info(
                "fold %s %-20s inner %.3f threshold %.3f outer bal-acc %s",
                fold,
                rung,
                choice.inner_score,
                choice.threshold,
                f"{outer['balanced_accuracy']:.3f}" if outer else "n/a",
            )
    return CVResult(
        predictions=pd.concat(predictions, ignore_index=True),
        folds=pd.DataFrame(rows),
        assignment={k: list(v) for k, v in folds.items()},
    )


def fit_final(
    windows: pd.DataFrame, config: dict[str, Any], rung: str
) -> tuple[WindowClassifier, RungChoice]:
    """Choose settings by inner CV on all of ``windows`` and refit on them.

    This is the model to export and deploy; its expected performance is the
    cross-validation estimate, not anything measured on ``windows`` itself.
    """
    settings = _cv_settings(config)
    choice = choose_rung(rung, windows, config, **settings)
    model = fit_model(
        rung, choice.params, trainable(windows), config, settings["weighting"]
    )
    return model, choice
