import numpy as np
import pandas as pd
import pytest

from drowsiness.features.stream import (
    FEATURE_COLUMNS,
    build_feature_stream,
    compute_frame_features,
    eye_states,
    handle_gap,
)
from drowsiness.features.temporal import closure_duration, perclos
from drowsiness.landmarks.extractor import FrameLandmarks
from drowsiness.landmarks.indices import GROUPS, LANDMARK_SUBSET
from drowsiness.landmarks.table import frames_to_table

NAN = np.nan
THRESHOLD = 0.2


def synthetic_frame(index: int, lid: float, fps: float = 10.0) -> FrameLandmarks:
    """Face whose eyes have EAR = lid / 2 and whose mouth is closed (MAR 0)."""
    eye = [(0, 0), (1, lid), (3, lid), (4, 0), (3, -lid), (1, -lid)]
    mouth = [(0, 0), (1.5, 0), (3, 0), (4.5, 0), (6, 0), (4.5, 0), (3, 0), (1.5, 0)]
    coords = {i: (50.0, 50.0) for i in LANDMARK_SUBSET}
    for name, offset in (("right_eye", (10, 20)), ("left_eye", (30, 20))):
        for i, (x, y) in zip(GROUPS[name], eye, strict=True):
            coords[i] = (x + offset[0], y + offset[1])
    for i, (x, y) in zip(GROUPS["mouth"], mouth, strict=True):
        coords[i] = (x + 17, y + 40)
    points = np.array([(*coords[i], 0.0) for i in LANDMARK_SUBSET])
    return FrameLandmarks(
        frame_index=index,
        timestamp_ms=round(index * 1000 / fps),
        image_width=64,
        image_height=64,
        points=points,
        transform=np.eye(4),
        detection_confidence=None,
    )


def gap_stream(ear: list[float]) -> pd.DataFrame:
    """Minimal stream: NaN EAR marks a frame with no detected face."""
    ear = np.array(ear, dtype=float)
    return pd.DataFrame(
        {
            "frame_index": np.arange(len(ear)),
            "timestamp_ms": np.arange(len(ear)) * 100,
            "face_detected": ~np.isnan(ear),
            "ear": ear,
        }
    )


# --- build_feature_stream --------------------------------------------------


def test_stream_has_one_row_per_decoded_frame():
    table = frames_to_table(
        [synthetic_frame(0, 0.6), synthetic_frame(1, 0.2), synthetic_frame(3, 0.6)]
    )
    stream = build_feature_stream(table, decoded_frames=5, fps=10.0)

    assert list(stream["frame_index"]) == [0, 1, 2, 3, 4]
    assert list(stream["timestamp_ms"]) == [0, 100, 200, 300, 400]
    assert list(stream["face_detected"]) == [True, True, False, True, False]
    # EAR = lid / 2 for both eyes
    np.testing.assert_allclose(stream["ear"], [0.3, 0.1, NAN, 0.3, NAN])
    np.testing.assert_allclose(stream["mar"], [0, 0, NAN, 0, NAN])
    np.testing.assert_allclose(stream["yaw"], [0, 0, NAN, 0, NAN], atol=1e-12)
    assert set(FEATURE_COLUMNS) <= set(stream.columns)


def test_stream_with_no_detections_is_all_nan():
    stream = build_feature_stream(frames_to_table([]), decoded_frames=3, fps=10.0)
    assert not stream["face_detected"].any()
    assert stream["ear"].isna().all()


@pytest.mark.parametrize(
    "frames, decoded, fps, match",
    [
        ([0, 0], 3, 10.0, "duplicate"),
        ([0, 5], 3, 10.0, r"\[0, 3\)"),
        ([0, 1], 3, 25.0, "wrong fps"),
    ],
)
def test_build_stream_rejects_inconsistent_input(frames, decoded, fps, match):
    table = frames_to_table([synthetic_frame(i, 0.6) for i in frames])
    with pytest.raises(ValueError, match=match):
        build_feature_stream(table, decoded_frames=decoded, fps=fps)


# --- handle_gap ------------------------------------------------------------


def test_short_gap_is_held_long_gap_is_not():
    stream = gap_stream([0.3, 0.28, NAN, NAN, 0.31, NAN, NAN, NAN, NAN, 0.3])
    report = handle_gap(stream, max_gap_frames=2, columns=("ear",))

    np.testing.assert_allclose(
        report.stream["ear"], [0.3, 0.28, 0.28, 0.28, 0.31, NAN, NAN, NAN, NAN, 0.3]
    )
    assert list(report.stream["held"]) == [False, False, True, True] + [False] * 6
    assert report.gap_count == 2
    assert report.longest_gap_frames == 4
    assert report.held_frames == 2
    assert report.low_confidence is True


def test_gap_equal_to_limit_is_held():
    report = handle_gap(
        gap_stream([0.3, NAN, NAN, 0.3]), max_gap_frames=2, columns=("ear",)
    )
    np.testing.assert_allclose(report.stream["ear"], [0.3, 0.3, 0.3, 0.3])
    assert report.low_confidence is False


def test_leading_gap_cannot_be_held():
    report = handle_gap(
        gap_stream([NAN, NAN, 0.3, 0.3]), max_gap_frames=5, columns=("ear",)
    )
    assert report.stream["ear"].isna().tolist() == [True, True, False, False]
    assert report.held_frames == 0
    assert report.low_confidence is False  # short, just unfillable


def test_no_gaps():
    report = handle_gap(gap_stream([0.3, 0.3]), max_gap_frames=3, columns=("ear",))
    assert (report.gap_count, report.longest_gap_frames, report.low_confidence) == (
        0,
        0,
        False,
    )


def test_handle_gap_does_not_mutate_input():
    stream = gap_stream([0.3, NAN, 0.3])
    handle_gap(stream, max_gap_frames=3, columns=("ear",))
    assert np.isnan(stream.loc[1, "ear"])
    assert "held" not in stream.columns


def test_negative_limit_raises():
    with pytest.raises(ValueError):
        handle_gap(gap_stream([0.3]), max_gap_frames=-1, columns=("ear",))


# --- eye states ------------------------------------------------------------


def test_eye_states():
    states = eye_states(np.array([0.3, 0.1, NAN, 0.2]), THRESHOLD)
    assert list(states) == ["open", "closed", "no_face", "open"]


# --- eyes closed vs face missing (Phase 2 DoD) -----------------------------


def test_eyes_closed_and_face_missing_produce_different_states():
    """40 frames of closed eyes vs 40 frames with no face must not look alike."""
    open_ear, closed_ear = 0.3, 0.05
    before, during, after = [open_ear] * 10, 40, [open_ear] * 10

    eyes_closed = gap_stream(before + [closed_ear] * during + after)
    face_missing = gap_stream(before + [NAN] * during + after)

    closed_report = handle_gap(eyes_closed, max_gap_frames=15, columns=("ear",))
    missing_report = handle_gap(face_missing, max_gap_frames=15, columns=("ear",))
    ear_closed = closed_report.stream["ear"].to_numpy()
    ear_missing = missing_report.stream["ear"].to_numpy()
    t = eyes_closed["timestamp_ms"].to_numpy()

    # Per-frame states differ over the whole event.
    event = slice(10, 50)
    assert set(eye_states(ear_closed, THRESHOLD)[event]) == {"closed"}
    assert set(eye_states(ear_missing, THRESHOLD)[event]) == {"no_face"}

    # Session confidence differs.
    assert closed_report.low_confidence is False
    assert missing_report.low_confidence is True

    # Temporal features differ: closure accumulates only when actually seen.
    assert perclos(ear_closed, THRESHOLD) == pytest.approx(40 / 60)
    assert perclos(ear_missing, THRESHOLD) == 0.0  # 20 measured frames, all open
    assert np.nanmax(closure_duration(ear_closed, t, THRESHOLD)) == pytest.approx(3.9)
    assert np.isnan(closure_duration(ear_missing, t, THRESHOLD)[event]).all()


# --- full pipeline ---------------------------------------------------------


def test_compute_frame_features_end_to_end():
    # frames 0-1 open, 2-3 closed, 4 missing (held closed), 5 closed, 6 open
    frames = [synthetic_frame(i, 0.6) for i in (0, 1, 6)]
    frames += [synthetic_frame(i, 0.1) for i in (2, 3, 5)]
    table = frames_to_table(sorted(frames, key=lambda f: f.frame_index))

    report = compute_frame_features(
        table, decoded_frames=7, fps=10.0, max_gap_frames=2, closed_threshold=THRESHOLD
    )
    s = report.stream

    assert list(s["eye_state"]) == [
        "open",
        "open",
        "closed",
        "closed",
        "closed",
        "closed",
        "open",
    ]
    assert list(s["held"]) == [False] * 4 + [True] + [False] * 2
    np.testing.assert_allclose(s["closure_duration_s"], [0, 0, 0, 0.1, 0.2, 0.3, 0])
    assert report.summary() == {
        "max_gap_frames": 2,
        "gap_count": 1,
        "longest_gap_frames": 1,
        "held_frames": 1,
        "low_confidence": False,
    }
