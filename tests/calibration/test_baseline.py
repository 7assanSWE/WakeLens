import numpy as np
import pandas as pd
import pytest

from drowsiness.calibration.baseline import (
    EAR_BASELINE_TOO_LOW,
    EAR_SPREAD_TOO_WIDE,
    NO_VALID_FRAMES,
    TOO_FEW_VALID_FRAMES,
    WINDOW_TOO_SHORT,
    CalibrationError,
    CalibrationResult,
    calibrate_stream,
    compute_baseline,
    find_calibration_window,
    normalize,
    normalize_stream,
)

NAN = np.nan
FRAMES = 900  # 30 s at 30 fps
CHECKS = dict(min_valid_fraction=0.8, max_ear_rel_iqr=0.2, min_ear_baseline=0.15)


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
    assert result.ear_rel_iqr == pytest.approx(0.02 / 0.30)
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
    assert result.ear_rel_iqr == pytest.approx(0.125 / 0.275)  # 0.45 > 0.2
    assert result.ear_baseline == pytest.approx(0.275)


def test_all_missing_is_rejected():
    result = compute_baseline(np.full(FRAMES, NAN), np.full(FRAMES, NAN), **CHECKS)

    assert not result.is_acceptable
    assert result.rejection_reasons == (NO_VALID_FRAMES,)
    assert result.ear_baseline is None
    assert result.mar_baseline is None
    assert result.ear_iqr is None
    assert result.ear_rel_iqr is None
    assert (result.valid_frames, result.total_frames) == (0, 900)


def test_eyes_closed_during_calibration_is_rejected():
    result = compute_baseline(np.full(FRAMES, 0.08), clean_mar(), **CHECKS)

    assert not result.is_acceptable
    assert result.rejection_reasons == (EAR_BASELINE_TOO_LOW,)


# --- details ---------------------------------------------------------------


def test_spread_is_judged_relative_to_the_drivers_own_eyes():
    # Same relative jitter (+-3%) on a wide-eyed and a narrow-eyed driver:
    # absolute IQRs differ (0.018 vs 0.009) but the verdict must not.
    for baseline in (0.30, 0.15):
        ear = baseline * np.tile([0.97, 1.0, 1.03], FRAMES // 3)
        result = compute_baseline(
            ear, clean_mar(), **{**CHECKS, "min_ear_baseline": 0.1}
        )
        assert result.ear_rel_iqr == pytest.approx(0.06)
        assert result.is_acceptable


def test_every_failed_check_is_reported():
    # second half of 0.05..0.60: IQR 0.1375, median 0.4625 -> relative 0.30
    ear, mar = drop_frames(np.linspace(0.05, 0.60, FRAMES), clean_mar(), 0.5)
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
    result = CalibrationResult(None, None, None, None, 0, 0, (NO_VALID_FRAMES,))
    assert result.valid_fraction == 0.0


# --- normalize -------------------------------------------------------------


def test_normalize_scalar_hand_checked():
    assert normalize(0.15, 0.30) == pytest.approx(0.5)
    assert normalize(0.30, 0.30) == pytest.approx(1.0)


def test_normalize_array_keeps_nan():
    np.testing.assert_allclose(
        normalize(np.array([0.3, NAN, 0.06]), 0.3), [1.0, NAN, 0.2]
    )


@pytest.mark.parametrize("baseline", [None, 0.0, -0.3, NAN, np.inf])
def test_normalize_rejects_unusable_baseline(baseline):
    with pytest.raises(CalibrationError):
        normalize(0.3, baseline)


# --- calibrate_stream / normalize_stream -----------------------------------


def feature_stream(ear, mar=None, detected=None, fps=10.0) -> pd.DataFrame:
    ear = np.asarray(ear, dtype=float)
    n = len(ear)
    return pd.DataFrame(
        {
            "frame_index": np.arange(n),
            "timestamp_ms": np.round(np.arange(n) * 1000 / fps).astype(int),
            "face_detected": np.ones(n, bool) if detected is None else detected,
            "ear": ear,
            "ear_left": ear,
            "ear_right": ear,
            "mar": np.full(n, 0.05) if mar is None else mar,
        }
    )


STREAM_CHECKS = dict(duration_s=30, **CHECKS)


def test_calibrate_stream_uses_only_the_first_duration_seconds():
    # 30 s of clean open eyes at 10 fps, then 10 s of closed eyes
    ear = np.concatenate([np.tile([0.29, 0.30, 0.31], 100), np.full(100, 0.05)])
    result = calibrate_stream(feature_stream(ear), **STREAM_CHECKS)

    assert result.is_acceptable
    assert result.total_frames == 300
    assert result.ear_baseline == pytest.approx(0.30)


def test_calibrate_stream_ignores_held_values():
    ear = np.full(400, 0.30)
    detected = np.ones(400, bool)
    detected[:90] = False  # face lost for 9 s but values held by the gap policy
    result = calibrate_stream(feature_stream(ear, detected=detected), **STREAM_CHECKS)

    assert result.valid_frames == 210
    assert result.rejection_reasons == (TOO_FEW_VALID_FRAMES,)


def test_calibrate_stream_rejects_session_shorter_than_window():
    result = calibrate_stream(feature_stream(np.full(200, 0.30)), **STREAM_CHECKS)
    assert result.rejection_reasons == (WINDOW_TOO_SHORT,)


def test_calibrate_stream_rejects_empty_stream():
    with pytest.raises(ValueError, match="empty"):
        calibrate_stream(feature_stream([]), **STREAM_CHECKS)


def test_normalize_stream_adds_calibrated_columns():
    stream = feature_stream([0.30, 0.15, NAN], mar=np.array([0.05, 0.65, NAN]))
    result = CalibrationResult(0.30, 0.05, 0.01, 0.033, 300, 300, ())

    out = normalize_stream(stream, result)

    np.testing.assert_allclose(out["ear_norm"], [1.0, 0.5, NAN])
    np.testing.assert_allclose(out["ear_left_norm"], [1.0, 0.5, NAN])
    np.testing.assert_allclose(out["mar_delta"], [0.0, 0.6, NAN])
    assert "ear_norm" not in stream.columns  # input untouched


def test_normalize_stream_refuses_rejected_calibration():
    rejected = CalibrationResult(
        0.30, 0.05, 0.2, 0.67, 300, 300, (EAR_SPREAD_TOO_WIDE,)
    )
    with pytest.raises(CalibrationError, match=EAR_SPREAD_TOO_WIDE):
        normalize_stream(feature_stream([0.3]), rejected)


# --- calibration window search ----------------------------------------------


def noisy_then_stable(noisy_s: int, stable_s: int) -> np.ndarray:
    """10 fps: EAR alternating 0.2/0.4 (talking), then a steady 0.3."""
    return np.concatenate(
        [
            np.tile([0.2, 0.4], noisy_s * 5),
            np.tile([0.297, 0.3, 0.303], stable_s * 10 // 3),
        ]
    )


SEARCH = dict(duration_s=10, step_s=1.0, **CHECKS)


def test_calibrate_stream_with_start_offset():
    stream = feature_stream(noisy_then_stable(20, 30))
    assert not calibrate_stream(
        stream, **{**STREAM_CHECKS, "duration_s": 10}
    ).is_acceptable
    later = calibrate_stream(stream, start_s=20, **{**STREAM_CHECKS, "duration_s": 10})
    assert later.is_acceptable
    assert later.total_frames == 100
    assert later.ear_baseline == pytest.approx(0.3)


def test_search_finds_the_first_stable_window():
    start_s, result = find_calibration_window(
        feature_stream(noisy_then_stable(20, 30)), **SEARCH
    )
    # A window starting at s holds 5 * (20 - s) frames at each noisy extreme
    # (0.2 and 0.4). Its quartiles fall inside the steady values once that is
    # <= 24 of 100 frames, i.e. from s = 16: IQR is robust to partial talking.
    # s = 15 is also accepted (relative IQR 0.18) but 16+ is steadier (0.02).
    assert start_s == 16.0
    assert result.is_acceptable
    assert result.ear_baseline == pytest.approx(0.3)


def test_search_prefers_the_most_stable_window():
    ear = np.concatenate(
        [
            np.tile([0.28, 0.30, 0.32], 100),  # 0-30 s: acceptable, rel IQR ~0.13
            np.tile([0.297, 0.3, 0.303], 100),  # 30-60 s: steadier, rel IQR 0.02
        ]
    )
    start_s, result = find_calibration_window(feature_stream(ear), **SEARCH)
    # From s = 23 the wide segment's low tail (0.28) is under a quarter of
    # the window, so both quartiles sit in the steady part: relative IQR 0.02
    # beats the acceptable-but-wider 0.13 of the windows before it.
    assert start_s == 23.0
    assert result.ear_rel_iqr == pytest.approx(0.02, abs=0.001)


def test_search_without_an_acceptable_window_returns_the_first_rejection():
    stream = feature_stream(np.tile([0.2, 0.4], 200))
    start_s, result = find_calibration_window(stream, **SEARCH)
    assert start_s == 0.0
    assert result.rejection_reasons == (EAR_SPREAD_TOO_WIDE,)


def test_search_on_a_too_short_recording():
    start_s, result = find_calibration_window(
        feature_stream(np.full(50, 0.3)), **SEARCH
    )
    assert (start_s, result.rejection_reasons) == (0.0, (WINDOW_TOO_SHORT,))


def test_search_rejects_non_positive_step():
    with pytest.raises(ValueError, match="step_s"):
        find_calibration_window(
            feature_stream(np.full(200, 0.3)), **{**SEARCH, "step_s": 0}
        )
