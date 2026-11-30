"""Alert-level evaluation: replay window scores as the model's own alerts.

Window accuracy does not say how often a driver would be disturbed by a
false alarm or how long a drowsy driver would wait for a warning. This
module feeds each session's window scores, in time order, through
:class:`WindowAlertPolicy` (``evaluation.window_alert``) and counts what a
driver would experience if the model raised the alerts:

- **false alert episodes**: an alert (WARNING or above) that starts while
  the current window is labeled alert, per hour of alert-labeled time;
- **detection delay**: time from the end of a session's first drowsy-labeled
  window (the earliest a causal system can know) to the first alert at or
  after it; 0 if an alert is already active then;
- **missed sessions**: sessions with drowsy-labeled windows and no alert
  during any of them.

The device itself alerts on eye closure only (``deploy.alert``); that
needs the raw frame stream and is evaluated by the device replay
(``run_device.py --replay``). Unusable windows are skipped, as the device
skips windows it cannot measure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

SESSION_KEYS: tuple[str, ...] = ("subject_id", "session_id")


@dataclass(frozen=True)
class WindowAlertPolicy:
    """When window scores would raise and clear an alert (evaluation only).

    A window is drowsy when its score reaches ``score_threshold``;
    ``windows_to_warn`` drowsy windows in a row start an alert and
    ``windows_to_clear`` non-drowsy windows in a row end it.
    """

    score_threshold: float = 0.5
    windows_to_warn: int = 2
    windows_to_clear: int = 2

    def __post_init__(self) -> None:
        """Validate the run lengths."""
        if self.windows_to_warn < 1 or self.windows_to_clear < 1:
            raise ValueError("windows_to_warn and windows_to_clear must be >= 1")

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> WindowAlertPolicy:
        """Build from ``evaluation.window_alert``."""
        return cls(**config["evaluation"]["window_alert"])


def replay_session(
    session: pd.DataFrame, policy: WindowAlertPolicy, step_s: float
) -> dict[str, Any]:
    """Replay one session's windows and summarize the alerts.

    Args:
        session: One session's windows: ``end_ms``, ``score``, ``label``
            (0/1/NA); unusable windows already removed.
        policy: Window alert policy; its ``score_threshold`` decides drowsy
            windows.
        step_s: Window step, the time each scored window stands for.

    Returns:
        ``alert_episodes``, ``false_alert_episodes``, ``alert_hours``
        (alert-labeled time), ``drowsy_windows``, ``detected`` (None without
        drowsy windows), ``delay_s`` (None if not detected).

    Raises:
        ValueError: If a score is not finite.
    """
    session = session.sort_values("end_ms")
    labels = session["label"].to_numpy(dtype=np.float64, na_value=np.nan)
    times = session["end_ms"].to_numpy(dtype=np.float64) / 1000.0
    scores = session["score"].to_numpy(dtype=np.float64)

    episodes = false_episodes = 0
    first_drowsy_t = times[labels == 1][0] if (labels == 1).any() else None
    alert_during_drowsy = False
    delay_s: float | None = None
    active = False
    drowsy_run = clear_run = 0
    for t, score, label in zip(times, scores, labels, strict=True):
        if not math.isfinite(score):
            raise ValueError(f"Window score must be finite, got {score}")
        if score >= policy.score_threshold:
            drowsy_run, clear_run = drowsy_run + 1, 0
        else:
            drowsy_run, clear_run = 0, clear_run + 1
        if not active and drowsy_run >= policy.windows_to_warn:
            active = True
            episodes += 1
            if label == 0:
                false_episodes += 1
        elif active and clear_run >= policy.windows_to_clear:
            active = False
        if active and label == 1:
            alert_during_drowsy = True
        if (
            delay_s is None
            and first_drowsy_t is not None
            and t >= first_drowsy_t
            and active
        ):
            delay_s = float(t - first_drowsy_t)

    return {
        "windows": len(session),
        "alert_episodes": episodes,
        "false_alert_episodes": false_episodes,
        "alert_hours": float((labels == 0).sum()) * step_s / 3600.0,
        "drowsy_windows": int((labels == 1).sum()),
        "detected": None if first_drowsy_t is None else alert_during_drowsy,
        "delay_s": delay_s if alert_during_drowsy else None,
    }


def replay_predictions(
    predictions: pd.DataFrame,
    policy: WindowAlertPolicy,
    step_s: float,
    *,
    threshold_column: str | None = "threshold",
) -> pd.DataFrame:
    """Replay every session; one row per session.

    Args:
        predictions: Usable windows with ``subject_id``, ``session_id``,
            ``end_ms``, ``score``, ``label`` and, if ``threshold_column`` is
            set, the per-row decision threshold (the session's fold's), which
            replaces ``policy.score_threshold``.
        policy: Window alert policy (``evaluation.window_alert``).
        step_s: Window step in seconds.
        threshold_column: Column holding the decision threshold, or None to
            keep the policy's.
    """
    rows = []
    for key, session in predictions.groupby(list(SESSION_KEYS), sort=True):
        session_policy = policy
        if threshold_column is not None:
            session_policy = replace(
                policy, score_threshold=float(session[threshold_column].iloc[0])
            )
        rows.append(
            {
                **dict(zip(SESSION_KEYS, key, strict=True)),
                **replay_session(session, session_policy, step_s),
            }
        )
    return pd.DataFrame(rows)


def summarize_alerts(sessions: pd.DataFrame) -> dict[str, float]:
    """Totals over replayed sessions (rows of :func:`replay_predictions`)."""
    alert_hours = float(sessions["alert_hours"].sum()) if len(sessions) else 0.0
    false_episodes = int(sessions["false_alert_episodes"].sum()) if len(sessions) else 0
    drowsy = sessions[sessions["detected"].notna()] if len(sessions) else sessions
    delays = drowsy["delay_s"].dropna() if len(drowsy) else pd.Series(dtype=float)
    return {
        "sessions": len(sessions),
        "alert_hours": alert_hours,
        "false_alert_episodes": false_episodes,
        "false_alerts_per_hour": (
            false_episodes / alert_hours if alert_hours > 0 else float("nan")
        ),
        "drowsy_sessions": len(drowsy),
        "missed_drowsy_sessions": (
            int((~drowsy["detected"].astype(bool)).sum()) if len(drowsy) else 0
        ),
        "session_detection_rate": (
            float(drowsy["detected"].astype(bool).mean())
            if len(drowsy)
            else float("nan")
        ),
        "median_delay_s": float(delays.median()) if len(delays) else float("nan"),
    }


def coverage(windows: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Fraction of windows the system can score (``usable``), by label class.

    A model that is only accurate on the windows it can measure says little
    if it can measure few of them: low coverage on drowsy or night windows
    must be visible, not silently dropped from the accuracy figure.

    Args:
        windows: The full windows table (usable and unusable rows).
        by: Optional condition column to break the result down by.

    Returns:
        Columns ``[by,] label, windows, usable, coverage``; ``label`` is
        ``drowsy``, ``alert``, ``unlabeled`` or ``all``.
    """
    table = windows.assign(
        label_name=windows["label"].map({1: "drowsy", 0: "alert"}).fillna("unlabeled")
    )
    keys = [by] if by else []
    rows = []
    for name, part in [
        *table.groupby([*keys, "label_name"], sort=True),
        *(table.groupby(keys, sort=True) if keys else [((), table)]),
    ]:
        name = name if isinstance(name, tuple) else (name,)
        label = name[-1] if len(name) > len(keys) else "all"
        usable = int(part["usable"].astype(bool).sum())
        rows.append(
            {
                **dict(zip(keys, name[: len(keys)], strict=True)),
                "label": label,
                "windows": len(part),
                "usable": usable,
                "coverage": usable / len(part) if len(part) else float("nan"),
            }
        )
    return pd.DataFrame(rows)
