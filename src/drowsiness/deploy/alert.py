"""Deterministic alert logic: eye closure in, alert level out.

Two simple rules, driven only by how long the eyes stay closed:

- **Mild** (``WARNING``): the eyes stay closed for ``mild_closure_s``.
- **Severe** (``ALARM``): the eyes stay closed for ``severe_closure_s``, or a
  second mild closure starts within ``repeat_window_s`` of the previous one.
- **Stop**: once the driver is awake - eyes open for ``open_to_clear_s`` -
  the alert stops, as long as it has been on for ``min_alert_s`` (so a
  buzz is never too short to notice).

While the face is not measured (``closure_s`` is NaN) nothing is raised or
cleared; the pipeline resets the closure timer after a short gap.

The window model's score is not part of the alert: it lingers for the whole
window (30 s) after the eyes reopen, which kept alarms going for an awake
driver. It is still computed for the screen and the logs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any


class AlertLevel(IntEnum):
    """Escalating alert levels: none, mild (WARNING), severe (ALARM)."""

    NONE = 0
    WARNING = 1
    ALARM = 2


@dataclass(frozen=True)
class AlertPolicy:
    """Alert thresholds in seconds (``deploy.alert`` in the config)."""

    mild_closure_s: float = 0.8
    severe_closure_s: float = 2.0
    repeat_window_s: float = 30.0
    open_to_clear_s: float = 0.3
    min_alert_s: float = 1.0

    def __post_init__(self) -> None:
        """Validate the thresholds."""
        if not 0 < self.mild_closure_s < self.severe_closure_s:
            raise ValueError("Need 0 < mild_closure_s < severe_closure_s")
        if min(self.repeat_window_s, self.open_to_clear_s, self.min_alert_s) < 0:
            raise ValueError("Alert durations must be >= 0")

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> AlertPolicy:
        """Build from ``deploy.alert``."""
        return cls(**config["deploy"]["alert"])


@dataclass(frozen=True)
class AlertEvent:
    """A level change, for logs."""

    t_s: float
    old: AlertLevel
    new: AlertLevel
    reason: str


@dataclass
class AlertController:
    """Turns the running eye-closure duration of each frame into an alert level."""

    policy: AlertPolicy
    events: list[AlertEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Start with no alert."""
        self._level = AlertLevel.NONE
        self._raised_at = 0.0
        self._open_since: float | None = None
        self._last_mild_at: float | None = None
        self._closure_counted = False  # the current closure already raised mild

    @property
    def level(self) -> AlertLevel:
        """Current alert level."""
        return self._level

    def _set(self, level: AlertLevel, t_s: float, reason: str) -> AlertLevel:
        if level != self._level:
            self.events.append(AlertEvent(t_s, self._level, level, reason))
            self._level = level
        return level

    def _raise(self, level: AlertLevel, t_s: float, reason: str) -> AlertLevel:
        self._raised_at = t_s
        return self._set(max(level, self._level), t_s, reason)

    def on_frame(self, t_s: float, closure_s: float) -> AlertLevel:
        """Update with one frame's running eye-closure duration (0 = eyes open).

        ``closure_s`` is NaN when the face is not measured; that neither
        raises nor clears an alert.
        """
        p = self.policy
        if math.isnan(closure_s):
            return self._level
        if closure_s > 0:
            self._open_since = None
            if closure_s >= p.mild_closure_s and not self._closure_counted:
                self._mild(t_s, closure_s)
            if closure_s >= p.severe_closure_s and self._level < AlertLevel.ALARM:
                self._raise(AlertLevel.ALARM, t_s, f"eyes closed {closure_s:.1f} s")
            return self._level

        self._closure_counted = False
        if self._level == AlertLevel.NONE:
            return self._level
        if self._open_since is None:
            self._open_since = t_s
        if (
            t_s - self._open_since >= p.open_to_clear_s
            and t_s - self._raised_at >= p.min_alert_s
        ):
            return self._set(AlertLevel.NONE, t_s, "eyes open again")
        return self._level

    def _mild(self, t_s: float, closure_s: float) -> None:
        """A closure reached the mild threshold: mild, or severe if it repeats."""
        self._closure_counted = True
        previous, self._last_mild_at = self._last_mild_at, t_s
        if previous is not None and t_s - previous <= self.policy.repeat_window_s:
            self._raise(
                AlertLevel.ALARM,
                t_s,
                f"second mild closure within {t_s - previous:.0f} s",
            )
        else:
            self._raise(AlertLevel.WARNING, t_s, f"eyes closed {closure_s:.1f} s")
