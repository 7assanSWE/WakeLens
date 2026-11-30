"""Frame-by-frame calibration for live use (recording tool, on-device pipeline).

Collects EAR/MAR as frames arrive and, once the calibration window has
passed, produces the same :class:`CalibrationResult` that
:func:`calibrate_stream` would compute offline on the recorded video: a frame
belongs to the window when ``timestamp_ms < duration_s * 1000``, and frames
without a detected face count as missing.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from drowsiness.calibration.baseline import CalibrationResult, compute_baseline
from drowsiness.config import require
from drowsiness.features.geometry import ear, mar
from drowsiness.landmarks.extractor import FrameLandmarks


class LiveCalibrator:
    """Accumulates a calibration window one frame at a time."""

    def __init__(
        self,
        *,
        duration_s: float,
        min_valid_fraction: float,
        max_ear_rel_iqr: float,
        min_ear_baseline: float,
    ) -> None:
        """Create a calibrator with the Phase 3 acceptance thresholds."""
        if duration_s <= 0:
            raise ValueError(f"duration_s must be positive, got {duration_s}")
        self.duration_ms = duration_s * 1000.0
        self._checks = {
            "min_valid_fraction": min_valid_fraction,
            "max_ear_rel_iqr": max_ear_rel_iqr,
            "min_ear_baseline": min_ear_baseline,
        }
        self._ear: list[float] = []
        self._mar: list[float] = []
        self._last_ms: float | None = None
        self.complete = False

    @classmethod
    def from_config(
        cls, config: dict[str, Any], *, live: bool = False
    ) -> LiveCalibrator:
        """Build from the ``calibration`` config section.

        ``live=True`` uses ``live_duration_s`` (the detector on a driver)
        instead of ``duration_s`` (recordings, whose protocol fixes it).
        """
        section = require(config, "calibration")
        return cls(
            duration_s=section["live_duration_s" if live else "duration_s"],
            min_valid_fraction=section["min_valid_fraction"],
            max_ear_rel_iqr=section["max_ear_rel_iqr"],
            min_ear_baseline=section["min_ear_baseline"],
        )

    @property
    def frames(self) -> int:
        """Frames collected inside the window so far."""
        return len(self._ear)

    @property
    def detected_frames(self) -> int:
        """Collected frames with a detected face."""
        return int(np.sum(~np.isnan(self._ear)))

    def add(self, timestamp_ms: float, landmarks: FrameLandmarks | None) -> bool:
        """Add one frame; return True once the window is complete.

        The first frame at or past the end of the window is not collected; it
        only marks the calibration as complete.

        Raises:
            ValueError: If timestamps do not strictly increase.
            RuntimeError: If called after the window completed.
        """
        if self.complete:
            raise RuntimeError("Calibration window already complete")
        if self._last_ms is not None and timestamp_ms <= self._last_ms:
            raise ValueError(
                f"Timestamps must strictly increase: {timestamp_ms} <= {self._last_ms}"
            )
        self._last_ms = timestamp_ms
        if timestamp_ms >= self.duration_ms:
            self.complete = True
            return True
        if landmarks is None:
            self._ear.append(np.nan)
            self._mar.append(np.nan)
        else:
            left = ear(landmarks.group("left_eye"))
            right = ear(landmarks.group("right_eye"))
            self._ear.append((left + right) / 2.0)
            self._mar.append(mar(landmarks.group("mouth")))
        return False

    def result(self) -> CalibrationResult:
        """The calibration verdict for the collected window.

        Raises:
            RuntimeError: If the window is not complete yet or is empty.
        """
        if not self.complete:
            raise RuntimeError("Calibration window not complete yet")
        if not self._ear:
            raise RuntimeError("No frames were collected in the calibration window")
        return compute_baseline(
            np.array(self._ear), np.array(self._mar), **self._checks
        )
