import numpy as np
import pytest

from drowsiness.calibration.baseline import (
    EAR_BASELINE_TOO_LOW,
    EAR_SPREAD_TOO_WIDE,
    NO_VALID_FRAMES,
    TOO_FEW_VALID_FRAMES,
    CalibrationError,
    CalibrationResult,
    compute_baseline,
)

NAN = np.nan
FRAMES = 900  # 30 s at 30 fps
CHECKS = dict(min_valid_fraction=0.8, max_ear_iqr=0.05, min_ear_baseline=0.15)


def clean_ear() -> np.ndarray:
    """Open eyes: 0.29 / 0.30 / 0.31 repeating, i.e. median 0.30, IQR 0.02."""
    return np.tile([0.29, 0.30, 0.31], FRAMES // 3)


def clean_mar() -> np.ndarray:
    return np.full(FRAMES, 0.05)


def drop_frames(ear: np.ndarray, mar: np.ndarray, fraction: float):
    """NaN out the first `fraction` of frames (face not detected)."""
    ear, mar = ear.copy(), mar.copy()
    n = round(fraction * len(ear))
    ear[:n] = NAN
    mar[:n] = NAN
    return ear, mar


# --- DoD: one clean stream accepted ----------------------------------------


def test_clean_stream_is_accepted_with_hand_checked_baseline():
    result = compute_baseline(clean_ear(), clean_mar(), **CHECKS)

    assert result.is_acceptable
    assert result.rejection_reasons == ()
    assert result.ear_baseline == pytest.approx(0.30)
    assert result.ear_iqr == pytest.approx(0.02)
    assert result.mar_baseline == pytest.approx(0.05)
    assert (result.valid_frames, result.total_frames) == (900, 900)


def test_clean_stream_with_blinks_and_dropouts_is_accepted():
    ear, mar = clean_ear(), clean_mar()
    for start in (100, 400, 700):  # three 4-frame blinks
        ear[start : start + 4] = 0.05
    ear, mar = drop_frames(ear, mar, 0.1)  # 10% of frames without a face

    result = compute_baseline(ear, mar, **CHECKS)

    assert result.is_acceptable
    assert result.ear_baseline == pytest.approx(0.30)  # blinks don't move the median
    assert result.valid_frames == 810
    assert result.valid_fraction == pytest.approx(0.9)


# --- DoD: deliberately broken streams rejected, one case each --------------


def test_too_few_valid_frames_is_rejected():
    ear, mar = drop_frames(clean_ear(), clean_mar(), 0.3)  # 70% valid < 80%
    result = compute_baseline(ear, mar, **CHECKS)

    assert not result.is_acceptable
    assert result.rejection_reasons == (TOO_FEW_VALID_FRAMES,)
    assert result.valid_fraction == pytest.approx(0.7)
    assert result.ear_baseline == pytest.approx(0.30)  # still reported for diagnosis


def test_wide_ear_spread_from_head_movement_is_rejected():
    # EAR drifting 0.15 -> 0.40 as the head turns: IQR = 0.25 / 2 = 0.125
    ear = np.linspace(0.15, 0.40, FRAMES)
    result = compute_baseline(ear, clean_mar(), **CHECKS)

    assert not result.is_acceptable
    assert result.rejection_reasons == (EAR_SPREAD_TOO_WIDE,)
    assert result.ear_iqr == pytest.approx(0.125)
    assert result.ear_baseline == pytest.approx(0.275)


def test_all_missing_is_rejected():
    result = compute_baseline(np.full(FRAMES, NAN), np.full(FRAMES, NAN), **CHECKS)

    assert not result.is_acceptable
    assert result.rejection_reasons == (NO_VALID_FRAMES,)
    assert result.ear_baseline is None
    assert result.mar_baseline is None
    assert result.ear_iqr is None
    assert (result.valid_frames, result.total_frames) == (0, 900)


def test_eyes_closed_during_calibration_is_rejected():
    result = compute_baseline(np.full(FRAMES, 0.08), clean_mar(), **CHECKS)

    assert not result.is_acceptable
    assert result.rejection_reasons == (EAR_BASELINE_TOO_LOW,)


# --- details ---------------------------------------------------------------


def test_every_failed_check_is_reported():
    ear, mar = drop_frames(np.linspace(0.15, 0.40, FRAMES), clean_mar(), 0.5)
    result = compute_baseline(ear, mar, **CHECKS)
    assert result.rejection_reasons == (TOO_FEW_VALID_FRAMES, EAR_SPREAD_TOO_WIDE)


def test_valid_fraction_exactly_at_limit_is_accepted():
    ear, mar = drop_frames(clean_ear(), clean_mar(), 0.2)
    assert compute_baseline(ear, mar, **CHECKS).is_acceptable


def test_frame_missing_only_mar_is_not_valid():
    mar = clean_mar()
    mar[:300] = NAN
    result = compute_baseline(clean_ear(), mar, **CHECKS)
    assert result.valid_frames == 600
    assert result.rejection_reasons == (TOO_FEW_VALID_FRAMES,)


@pytest.mark.parametrize(
    "ear, mar",
    [
        (np.array([]), np.array([])),
        (np.zeros(3), np.zeros(4)),
        (np.zeros((2, 2)), np.zeros((2, 2))),
    ],
)
def test_malformed_streams_raise(ear, mar):
    with pytest.raises(ValueError, match="1-D"):
        compute_baseline(ear, mar, **CHECKS)


def test_require_acceptable():
    compute_baseline(clean_ear(), clean_mar(), **CHECKS).require_acceptable()
    rejected = compute_baseline(np.full(FRAMES, NAN), np.full(FRAMES, NAN), **CHECKS)
    with pytest.raises(CalibrationError, match=NO_VALID_FRAMES):
        rejected.require_acceptable()


def test_to_dict_includes_derived_fields():
    d = compute_baseline(clean_ear(), clean_mar(), **CHECKS).to_dict()
    assert d["is_acceptable"] is True
    assert d["valid_fraction"] == 1.0
    assert d["rejection_reasons"] == []


def test_valid_fraction_of_empty_result_is_zero():
    result = CalibrationResult(None, None, None, 0, 0, (NO_VALID_FRAMES,))
    assert result.valid_fraction == 0.0
