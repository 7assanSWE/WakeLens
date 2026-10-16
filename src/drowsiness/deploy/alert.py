"""Deterministic alert logic: model scores in, alert level out.

The alert is never driven by a single raw model output. Two sources feed it:

- **Windows** (every ``step_s``): a window is drowsy when its score reaches
  ``score_threshold``. ``windows_to_warn`` consecutive drowsy windows raise a
  WARNING; if drowsiness continues for ``escalate_after_s`` it becomes an
  ALARM. ``windows_to_clear`` consecutive non-drowsy windows clear either.
- **Frames**: eyes continuously closed for ``eyes_closed_warning_s`` raise a
  WARNING at once, and for ``eyes_closed_alarm_s`` an ALARM (a microsleep
  cannot wait for the next window). Either latches until the eyes are open
  again and ``alarm_min_s`` has passed since it was raised.

The reported level is the higher of the two.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any


class AlertLevel(IntEnum):
    """Escalating alert levels (e.g. none / vibration / sound + LED)."""

    NONE = 0
    WARNING = 1
    ALARM = 2


@dataclass(frozen=True)
class AlertPolicy:
    """Alert thresholds (``deploy.alert`` in the config)."""

    score_threshold: float
    windows_to_warn: int
    windows_to_clear: int
    escalate_after_s: float
    eyes_closed_alarm_s: float
    alarm_min_s: float
    eyes_closed_warning_s: float | None = None  # None: no eye-closure WARNING

    def __post_init__(self) -> None:
        """Validate the thresholds."""
        if self.windows_to_warn < 1 or self.windows_to_clear < 1:
            raise ValueError("windows_to_warn and windows_to_clear must be >= 1")
        if min(self.escalate_after_s, self.eyes_closed_alarm_s, self.alarm_min_s) < 0:
            raise ValueError("Alert durations must be >= 0")
        warning = self.eyes_closed_warning_s
        if warning is not None and not 0 < warning < self.eyes_closed_alarm_s:
            raise ValueError(
                "eyes_closed_warning_s must be > 0 and below eyes_closed_alarm_s"
            )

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
    """Feeds window scores and per-frame eye closure into the alert level."""

    policy: AlertPolicy
    events: list[AlertEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Start with no alert."""
        self._window_level = AlertLevel.NONE
        self._drowsy_run = 0
        self._clear_run = 0
        self._drowsy_since: float | None = None
        self._warned_at = 0.0
        self._eyes_level = AlertLevel.NONE
        self._eyes_since = 0.0
        self._level = AlertLevel.NONE

    @property
    def level(self) -> AlertLevel:
        """Current alert level."""
        return self._level

    def _update(self, t_s: float, reason: str) -> AlertLevel:
        new = max(self._window_level, self._eyes_level)
        if new != self._level:
            self.events.append(AlertEvent(t_s, self._level, new, reason))
            self._level = new
        return new

    def on_window(self, t_s: float, score: float) -> AlertLevel:
        """Update with a window score (``t_s`` = window end time).

        Raises:
            ValueError: If the score is not finite.
        """
        if not math.isfinite(score):
            raise ValueError(f"Window score must be finite, got {score}")
        p = self.policy
        if score >= p.score_threshold:
            self._drowsy_run += 1
            self._clear_run = 0
            if self._drowsy_since is None:
                self._drowsy_since = t_s
        else:
            self._clear_run += 1
            self._drowsy_run = 0
            self._drowsy_since = None

        reason = f"window score {score:.2f}"
        if self._window_level == AlertLevel.NONE:
            if self._drowsy_run >= p.windows_to_warn:
                self._window_level = AlertLevel.WARNING
                self._warned_at = t_s
                reason += f" ({self._drowsy_run} drowsy windows)"
        elif self._clear_run >= p.windows_to_clear:
            self._window_level = AlertLevel.NONE
            reason += f" ({self._clear_run} alert windows)"
        elif (
            self._window_level == AlertLevel.WARNING
            and self._drowsy_run > 0
            and t_s - self._warned_at >= p.escalate_after_s
        ):
            self._window_level = AlertLevel.ALARM
            reason += f" (drowsy for {t_s - self._warned_at:.0f} s since warning)"
        return self._update(t_s, reason)

    def on_frame(self, t_s: float, closure_s: float) -> AlertLevel:
        """Update with the running eye-closure duration of one frame.

        ``closure_s`` is NaN when the face is not measured; that neither
        raises nor clears an eye-closure alert.
        """
        p = self.policy
        if math.isnan(closure_s):
            return self._level
        if closure_s >= p.eyes_closed_alarm_s and self._eyes_level < AlertLevel.ALARM:
            return self._raise_eyes(AlertLevel.ALARM, t_s, closure_s)
        if (
            p.eyes_closed_warning_s is not None
            and closure_s >= p.eyes_closed_warning_s
            and self._eyes_level == AlertLevel.NONE
        ):
            return self._raise_eyes(AlertLevel.WARNING, t_s, closure_s)
        if (
            self._eyes_level != AlertLevel.NONE
            and closure_s == 0.0
            and t_s - self._eyes_since >= p.alarm_min_s
        ):
            self._eyes_level = AlertLevel.NONE
            return self._update(t_s, "eyes open again")
        return self._level

    def _raise_eyes(
        self, level: AlertLevel, t_s: float, closure_s: float
    ) -> AlertLevel:
        self._eyes_level, self._eyes_since = level, t_s
        return self._update(t_s, f"eyes closed {closure_s:.1f} s")
