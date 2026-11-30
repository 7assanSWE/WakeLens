import numpy as np
import pytest

from drowsiness.calibration.baseline import (
    NO_VALID_FRAMES,
    TOO_FEW_VALID_FRAMES,
    calibrate_stream,
)
from drowsiness.calibration.live import LiveCalibrator
from drowsiness.config import load_config
from drowsiness.features.stream import build_feature_stream
from drowsiness.landmarks.extractor import FrameLandmarks
from drowsiness.landmarks.indices import GROUPS, LANDMARK_SUBSET
from drowsiness.landmarks.table import frames_to_table

CHECKS = dict(min_valid_fraction=0.8, max_ear_rel_iqr=0.2, min_ear_baseline=0.15)
FPS = 10.0


def face(index: int, lid: float) -> FrameLandmarks:
    """Synthetic face with EAR = lid / 2 and a closed mouth."""
    eye = [(0, 0), (1, lid), (3, lid), (4, 0), (3, -lid), (1, -lid)]
    mouth = [(0, 0), (1.5, 0), (3, 0), (4.5, 0), (6, 0), (4.5, 0), (3, 0), (1.5, 0)]
    coords = {i: (50.0, 50.0) for i in LANDMARK_SUBSET}
    for name, dx in (("right_eye", 10), ("left_eye", 30)):
        for i, (x, y) in zip(GROUPS[name], eye, strict=True):
            coords[i] = (x + dx, y + 20)
    for i, (x, y) in zip(GROUPS["mouth"], mouth, strict=True):
        coords[i] = (x + 17, y + 40)
    return FrameLandmarks(
        frame_index=index,
        timestamp_ms=round(index * 1000 / FPS),
        image_width=64,
        image_height=64,
        points=np.array([(*coords[i], 0.0) for i in LANDMARK_SUBSET]),
        transform=np.eye(4),
        detection_confidence=None,
    )


def feed(calibrator: LiveCalibrator, frames: list[FrameLandmarks | None]) -> None:
    for i, frame in enumerate(frames):
        if calibrator.add(round(i * 1000 / FPS), frame):
            return


def test_clean_window_is_accepted_and_stops_at_duration():
    cal = LiveCalibrator(duration_s=3, **CHECKS)
    lids = [0.58, 0.6, 0.62] * 20  # EAR 0.29 / 0.30 / 0.31
    frames = [face(i, lid) for i, lid in enumerate(lids)]

    feed(cal, frames)

    assert cal.complete
    assert cal.frames == 30  # frames at 0..2900 ms; the 3000 ms frame closes it
    result = cal.result()
    assert result.is_acceptable
    assert result.ear_baseline == pytest.approx(0.30)


def test_matches_offline_calibration_on_the_same_frames():
    """Live and offline (calibrate_stream) must agree on the same video."""
    rng = np.random.default_rng(0)
    frames: list[FrameLandmarks | None] = []
    for i in range(60):
        frames.append(None if rng.random() < 0.15 else face(i, rng.uniform(0.5, 0.7)))

    live = LiveCalibrator(duration_s=3, **CHECKS)
    feed(live, frames)
    table = frames_to_table([f for f in frames if f is not None])
    stream = build_feature_stream(table, decoded_frames=60, fps=FPS)
    offline = calibrate_stream(stream, duration_s=3, **CHECKS)

    assert live.result() == offline


def test_missing_faces_reject():
    cal = LiveCalibrator(duration_s=2, **CHECKS)
    feed(cal, [None] * 6 + [face(i, 0.6) for i in range(6, 21)])
    assert cal.detected_frames == 14
    assert cal.result().rejection_reasons == (TOO_FEW_VALID_FRAMES,)


def test_no_face_at_all_rejects():
    cal = LiveCalibrator(duration_s=1, **CHECKS)
    feed(cal, [None] * 11)
    assert cal.result().rejection_reasons == (NO_VALID_FRAMES,)


def test_misuse_raises():
    cal = LiveCalibrator(duration_s=1, **CHECKS)
    with pytest.raises(RuntimeError, match="not complete"):
        cal.result()
    cal.add(0, None)
    with pytest.raises(ValueError, match="strictly increase"):
        cal.add(0, None)
    cal.add(1000, None)
    with pytest.raises(RuntimeError, match="already complete"):
        cal.add(1100, None)
    with pytest.raises(ValueError, match="positive"):
        LiveCalibrator(duration_s=0, **CHECKS)


def test_empty_window_raises():
    cal = LiveCalibrator(duration_s=1, **CHECKS)
    cal.add(1000, None)  # first frame already past the window
    with pytest.raises(RuntimeError, match="No frames"):
        cal.result()


def test_from_config():
    cal = LiveCalibrator.from_config(load_config())
    assert cal.duration_ms == load_config()["calibration"]["duration_s"] * 1000


def test_from_config_live_uses_the_shorter_live_duration():
    cal = LiveCalibrator.from_config(load_config(), live=True)
    assert cal.duration_ms == 15_000
