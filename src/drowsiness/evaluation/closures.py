"""Eye-closure episodes and how often they reach an alert threshold.

Used to choose ``deploy.alert.mild_closure_s`` from data: a closure
length that alert drivers seldom reach (few false alarms per hour) but drowsy
drivers do. Closures follow the live pipeline's rule - a frame is closed when
``ear_norm < closed_threshold`` - and an episode's duration is the largest
running closure time the alert controller would see during it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

EPISODE_COLUMNS = ("start", "frames", "duration_s")


def closure_episodes(
    ear_norm: np.ndarray, fps: float, closed_threshold: float
) -> pd.DataFrame:
    """Runs of consecutive closed-eye frames.

    A frame without a measurement (NaN) ends a run, as in the live pipeline.

    Args:
        ear_norm: Normalized EAR per frame (EAR / calibration baseline).
        fps: Frame rate of the stream.
        closed_threshold: ``ear_norm`` below this means eyes closed.

    Returns:
        One row per episode: ``start`` (frame index), ``frames`` and
        ``duration_s`` = ``(frames - 1) / fps``, the running closure time on
        the episode's last frame (one closed frame = 0 s).

    Raises:
        ValueError: If ``fps`` is not positive.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    closed = np.asarray(ear_norm, dtype=float) < closed_threshold  # NaN -> False
    edges = np.diff(np.concatenate(([0], closed.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    frames = np.flatnonzero(edges == -1) - starts
    return pd.DataFrame(
        {"start": starts, "frames": frames, "duration_s": (frames - 1) / fps}
    )


def threshold_table(
    episodes: pd.DataFrame,
    hours: Mapping[int, float],
    thresholds: Sequence[float],
) -> pd.DataFrame:
    """Would-be alerts per hour of alert and of drowsy footage, per threshold.

    Every episode reaching a threshold counts as one alert. The live alert
    stays on for at least ``min_alert_s``, which can merge close episodes, so
    these counts are an upper bound.

    Args:
        episodes: Episodes with ``duration_s`` and ``label`` (0 alert,
            1 drowsy; other rows are ignored).
        hours: Hours of footage per label, e.g. ``{0: 0.4, 1: 0.6}``.
        thresholds: Closure lengths in seconds to evaluate.

    Returns:
        One row per threshold: ``threshold_s``, ``alert_episodes``,
        ``false_alarms_per_hour`` (alert footage), ``drowsy_episodes``,
        ``drowsy_alerts_per_hour`` (drowsy footage).
    """
    rows = []
    for threshold in thresholds:
        reached = episodes[episodes["duration_s"] >= threshold]
        counts = {label: int((reached["label"] == label).sum()) for label in (0, 1)}
        rows.append(
            {
                "threshold_s": threshold,
                "alert_episodes": counts[0],
                "false_alarms_per_hour": _per_hour(counts[0], hours.get(0, 0.0)),
                "drowsy_episodes": counts[1],
                "drowsy_alerts_per_hour": _per_hour(counts[1], hours.get(1, 0.0)),
            }
        )
    return pd.DataFrame(rows)


def _per_hour(count: int, hours: float) -> float:
    return count / hours if hours > 0 else float("nan")
