"""Label and session-metadata files, and per-frame label assignment.

Two dataset-independent CSV formats (a per-dataset converter produces them
from the dataset's native annotations):

``labels.csv`` - one row per labeled time interval:
    ``subject_id, session_id, start_ms, end_ms, label``
    Frames with ``start_ms <= timestamp_ms < end_ms`` get ``label``
    (1 drowsy, 0 alert). Frames covered by no interval are unlabeled.

``sessions.csv`` - one row per session:
    ``subject_id, session_id`` plus any condition-tag columns
    (e.g. ``lighting``, ``glasses``), copied into every window.

``calibration.csv`` (optional) - which session calibrates which:
    ``subject_id, session_id, calibration_session_id``. A session listed
    here is normalized against the first seconds of another recording of
    the same subject (e.g. an all-alert one) instead of its own start.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LABEL_COLUMNS: tuple[str, ...] = (
    "subject_id",
    "session_id",
    "start_ms",
    "end_ms",
    "label",
)
SESSION_KEY: tuple[str, ...] = ("subject_id", "session_id")
CALIBRATION_COLUMNS: tuple[str, ...] = (*SESSION_KEY, "calibration_session_id")


def _read_csv(path: str | Path, required: tuple[str, ...]) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    table = pd.read_csv(path, dtype={"subject_id": str, "session_id": str})
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return table


def load_label_intervals(path: str | Path) -> pd.DataFrame:
    """Load and validate a ``labels.csv`` file.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: On missing columns, labels other than 0/1, or intervals
            with ``end_ms <= start_ms``.
    """
    table = _read_csv(path, LABEL_COLUMNS)
    bad_labels = set(table["label"].unique()) - {0, 1}
    if bad_labels:
        raise ValueError(f"{path}: labels must be 0 or 1, got {sorted(bad_labels)}")
    empty = table[table["end_ms"] <= table["start_ms"]]
    if not empty.empty:
        raise ValueError(f"{path}: intervals with end_ms <= start_ms:\n{empty}")
    return table


def load_sessions(path: str | Path) -> pd.DataFrame:
    """Load and validate a ``sessions.csv`` file.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: On missing key columns or duplicate sessions.
    """
    table = _read_csv(path, SESSION_KEY)
    duplicated = table.duplicated(list(SESSION_KEY), keep=False)
    if duplicated.any():
        raise ValueError(f"{path}: duplicate sessions:\n{table[duplicated]}")
    return table


def load_calibration_map(path: str | Path) -> dict[tuple[str, str], str]:
    """Load a ``calibration.csv`` as ``{(subject, session): calibration session}``.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: On missing columns or a session listed twice.
    """
    table = _read_csv(path, CALIBRATION_COLUMNS).astype({"calibration_session_id": str})
    duplicated = table.duplicated(list(SESSION_KEY), keep=False)
    if duplicated.any():
        raise ValueError(f"{path}: sessions listed twice:\n{table[duplicated]}")
    return {
        (row.subject_id, row.session_id): row.calibration_session_id
        for row in table.itertuples(index=False)
    }


def frame_labels(timestamps_ms: np.ndarray, intervals: pd.DataFrame) -> np.ndarray:
    """Assign interval labels to frames.

    Args:
        timestamps_ms: Frame timestamps of one session.
        intervals: That session's rows of a labels table (``start_ms``,
            ``end_ms``, ``label``).

    Returns:
        Float array: the label per frame, ``NaN`` where no interval covers it.

    Raises:
        ValueError: If a frame is covered by intervals with different labels.
    """
    t = np.asarray(timestamps_ms)
    labels = np.full(t.shape, np.nan)
    for start, end, label in intervals[["start_ms", "end_ms", "label"]].itertuples(
        index=False
    ):
        covered = (t >= start) & (t < end)
        conflict = covered & ~np.isnan(labels) & (labels != label)
        if conflict.any():
            raise ValueError(
                f"Conflicting labels at {int(t[conflict][0])} ms "
                f"(interval {start}-{end} ms, label {label})"
            )
        labels[covered] = label
    return labels
