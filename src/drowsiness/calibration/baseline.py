"""Per-driver baseline calibration and ratio normalization.

At the start of a session the driver looks ahead with eyes open for
``calibration.duration_s`` seconds. The median EAR and MAR over that window
become the driver's baseline, and later features are expressed relative to
it (``EAR_norm = EAR / baseline``), which removes much of the between-person
variation in eye shape.

A calibration can be rejected; callers must check ``is_acceptable`` and
re-prompt (live) or skip/flag the session (offline). Normalizing against a
rejected calibration raises.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Rejection reasons (stable strings, recorded in reports/meta files).
NO_VALID_FRAMES = "no_valid_frames"
TOO_FEW_VALID_FRAMES = "too_few_valid_frames"
EAR_SPREAD_TOO_WIDE = "ear_spread_too_wide"
EAR_BASELINE_TOO_LOW = "ear_baseline_too_low"


class CalibrationError(ValueError):
    """Raised when a rejected or unusable calibration is used."""


@dataclass(frozen=True)
class CalibrationResult:
    """Outcome of a calibration attempt.

    Attributes:
        ear_baseline: Median EAR over valid frames (None if there were none).
        mar_baseline: Median MAR over valid frames (None if there were none).
        ear_iqr: Interquartile range of EAR over valid frames (None if none).
        valid_frames: Frames with both EAR and MAR measured.
        total_frames: Frames in the calibration window.
        rejection_reasons: Why the calibration was rejected; empty if accepted.
    """

    ear_baseline: float | None
    mar_baseline: float | None
    ear_iqr: float | None
    valid_frames: int
    total_frames: int
    rejection_reasons: tuple[str, ...]

    @property
    def is_acceptable(self) -> bool:
        """True when no acceptance check failed."""
        return not self.rejection_reasons

    @property
    def valid_fraction(self) -> float:
        """Fraction of window frames that were valid."""
        return self.valid_frames / self.total_frames if self.total_frames else 0.0

    def require_acceptable(self) -> None:
        """Raise :class:`CalibrationError` unless the calibration was accepted."""
        if not self.is_acceptable:
            raise CalibrationError(
                f"Calibration rejected: {', '.join(self.rejection_reasons)}"
            )

    def to_dict(self) -> dict[str, object]:
        """JSON-ready summary including derived fields."""
        return {
            "ear_baseline": self.ear_baseline,
            "mar_baseline": self.mar_baseline,
            "ear_iqr": self.ear_iqr,
            "valid_frames": self.valid_frames,
            "total_frames": self.total_frames,
            "valid_fraction": self.valid_fraction,
            "is_acceptable": self.is_acceptable,
            "rejection_reasons": list(self.rejection_reasons),
        }


def compute_baseline(
    ear_stream: np.ndarray,
    mar_stream: np.ndarray,
    *,
    min_valid_fraction: float,
    max_ear_iqr: float,
    min_ear_baseline: float,
) -> CalibrationResult:
    """Compute a driver's baseline from a calibration window and vet it.

    Pass raw measurements: ``NaN`` where no face was detected. Do not pass
    values filled by the gap policy, or the valid-frame check is meaningless.

    Acceptance checks (all must pass):

    - at least one valid frame (``no_valid_frames``);
    - valid fraction >= ``min_valid_fraction`` (``too_few_valid_frames``);
    - EAR IQR <= ``max_ear_iqr``, i.e. a stable open-eye reading, not head
      movement or looking away (``ear_spread_too_wide``);
    - median EAR >= ``min_ear_baseline``, i.e. eyes actually open
      (``ear_baseline_too_low``).

    Args:
        ear_stream: Per-frame EAR over the calibration window.
        mar_stream: Per-frame MAR aligned with ``ear_stream``.
        min_valid_fraction: Minimum fraction of frames with a face.
        max_ear_iqr: Maximum allowed EAR interquartile range.
        min_ear_baseline: Minimum allowed median EAR.

    Raises:
        ValueError: If the streams are empty, not 1-D, or of different lengths.
    """
    ear = np.asarray(ear_stream, dtype=np.float64)
    mar = np.asarray(mar_stream, dtype=np.float64)
    if ear.ndim != 1 or ear.size == 0 or ear.shape != mar.shape:
        raise ValueError(
            f"EAR and MAR must be non-empty 1-D arrays of equal length, "
            f"got {ear.shape} and {mar.shape}"
        )

    valid = np.isfinite(ear) & np.isfinite(mar)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return CalibrationResult(
            ear_baseline=None,
            mar_baseline=None,
            ear_iqr=None,
            valid_frames=0,
            total_frames=ear.size,
            rejection_reasons=(NO_VALID_FRAMES,),
        )

    ear_valid = ear[valid]
    ear_baseline = float(np.median(ear_valid))
    q25, q75 = np.percentile(ear_valid, [25, 75])
    ear_iqr = float(q75 - q25)

    reasons = []
    if n_valid / ear.size < min_valid_fraction:
        reasons.append(TOO_FEW_VALID_FRAMES)
    if ear_iqr > max_ear_iqr:
        reasons.append(EAR_SPREAD_TOO_WIDE)
    if ear_baseline < min_ear_baseline:
        reasons.append(EAR_BASELINE_TOO_LOW)

    return CalibrationResult(
        ear_baseline=ear_baseline,
        mar_baseline=float(np.median(mar[valid])),
        ear_iqr=ear_iqr,
        valid_frames=n_valid,
        total_frames=ear.size,
        rejection_reasons=tuple(reasons),
    )
