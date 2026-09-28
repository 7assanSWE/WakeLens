from dataclasses import dataclass

import cv2
import numpy as np
import pytest
from matplotlib import cbook

from drowsiness.config import load_config, require, resolve_path
from drowsiness.landmarks.extractor import (
    NUM_FACE_MESH_LANDMARKS,
    LandmarkExtractor,
    landmarks_to_frame,
    validate_frame,
)
from drowsiness.landmarks.indices import LANDMARK_SUBSET, LEFT_EYE, MOUTH, RIGHT_EYE

MODEL_PATH = resolve_path(require(load_config(), "landmarks.model_path"))
needs_model = pytest.mark.skipif(
    not MODEL_PATH.is_file(),
    reason="FaceLandmarker model missing; run scripts/download_models.py",
)


@dataclass
class FakeLandmark:
    x: float
    y: float
    z: float


def fake_face(n: int = NUM_FACE_MESH_LANDMARKS) -> list[FakeLandmark]:
    # Landmark i sits at normalized (i/1000, i/2000, -i/10000): easy to check.
    return [FakeLandmark(i / 1000, i / 2000, -i / 10000) for i in range(n)]


def make_frame(**overrides):
    kwargs = dict(frame_index=7, timestamp_ms=233, image_width=640, image_height=480)
    kwargs.update(overrides)
    return landmarks_to_frame(fake_face(), np.eye(4), **kwargs)


# --- pure conversion -------------------------------------------------------


def test_landmarks_are_scaled_to_pixels():
    frame = make_frame()
    # Landmark 33: normalized (0.033, 0.0165, -0.0033) on a 640x480 image.
    np.testing.assert_allclose(
        frame.point(33), [0.033 * 640, 0.0165 * 480, -0.0033 * 640]
    )


def test_points_are_row_aligned_with_subset():
    frame = make_frame()
    assert frame.points.shape == (len(LANDMARK_SUBSET), 3)
    for row, index in enumerate(LANDMARK_SUBSET):
        np.testing.assert_allclose(frame.points[row], frame.point(index))


def test_group_returns_points_in_group_order():
    frame = make_frame()
    eye = frame.group("right_eye")
    assert eye.shape == (6, 3)
    np.testing.assert_allclose(eye[:, 0], [i / 1000 * 640 for i in RIGHT_EYE])


def test_metadata_is_carried_through():
    frame = make_frame()
    assert (frame.frame_index, frame.timestamp_ms) == (7, 233)
    assert (frame.image_width, frame.image_height) == (640, 480)
    assert frame.detection_confidence is None
    np.testing.assert_array_equal(frame.transform, np.eye(4))


def test_point_outside_subset_raises():
    with pytest.raises(KeyError):
        make_frame().point(0)


def test_too_few_landmarks_raises():
    with pytest.raises(ValueError, match="478"):
        landmarks_to_frame(
            fake_face(100),
            np.eye(4),
            frame_index=0,
            timestamp_ms=0,
            image_width=640,
            image_height=480,
        )


def test_bad_transform_shape_raises():
    with pytest.raises(ValueError, match="4x4"):
        landmarks_to_frame(
            fake_face(),
            np.eye(3),
            frame_index=0,
            timestamp_ms=0,
            image_width=640,
            image_height=480,
        )


# --- frame validation ------------------------------------------------------


@pytest.mark.parametrize(
    "frame, match",
    [
        ([[0]], "numpy array"),
        (np.zeros((4, 4, 3), dtype=np.float32), "uint8"),
        (np.zeros((4, 4), dtype=np.uint8), "HxWx3"),
        (np.zeros((4, 4, 4), dtype=np.uint8), "HxWx3"),
        (np.zeros((0, 4, 3), dtype=np.uint8), "empty"),
    ],
)
def test_validate_frame_rejects_malformed(frame, match):
    with pytest.raises(ValueError, match=match):
        validate_frame(frame)


def test_validate_frame_accepts_bgr_image():
    validate_frame(np.zeros((4, 4, 3), dtype=np.uint8))


# --- real model ------------------------------------------------------------


@pytest.fixture
def extractor():
    with LandmarkExtractor.from_config(load_config()) as ex:
        yield ex


@pytest.fixture(scope="module")
def portrait() -> np.ndarray:
    # Public-domain portrait of Grace Hopper shipped with matplotlib.
    frame = cv2.imread(str(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False)))
    assert frame is not None
    return frame


def test_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_models"):
        LandmarkExtractor(tmp_path / "missing.task")


@needs_model
def test_black_frame_returns_none(extractor):
    black = np.zeros((480, 640, 3), dtype=np.uint8)
    assert extractor.extract_frame(black, timestamp_ms=0, frame_index=0) is None


@needs_model
def test_real_face_is_detected_with_plausible_geometry(extractor, portrait):
    frame = extractor.extract_frame(portrait, timestamp_ms=0, frame_index=0)
    assert frame is not None
    assert (frame.image_height, frame.image_width) == portrait.shape[:2]
    assert np.all(np.isfinite(frame.points))

    for eye in (RIGHT_EYE, LEFT_EYE):
        xs = np.array([frame.point(i)[0] for i in eye])
        ys = np.array([frame.point(i)[1] for i in eye])
        # p1 and p4 are the horizontal extremes of the eye.
        assert {int(np.argmin(xs)), int(np.argmax(xs))} == {0, 3}
        # Upper lid (p2, p3) is above the lower lid (p6, p5) in image space.
        assert ys[1] < ys[5] and ys[2] < ys[4]

    # Subject's right eye appears on the image's left in an unmirrored photo.
    assert frame.point(RIGHT_EYE[0])[0] < frame.point(LEFT_EYE[0])[0]
    # Mouth corners are the horizontal extremes of the inner-lip contour.
    mouth_x = np.array([frame.point(i)[0] for i in MOUTH])
    assert {int(np.argmin(mouth_x)), int(np.argmax(mouth_x))} == {0, 4}


@needs_model
def test_video_mode_rejects_non_increasing_timestamps(extractor, portrait):
    extractor.extract_frame(portrait, timestamp_ms=100, frame_index=0)
    with pytest.raises(ValueError, match="strictly increase"):
        extractor.extract_frame(portrait, timestamp_ms=100, frame_index=1)


@needs_model
def test_image_mode_ignores_timestamp_order(portrait):
    with LandmarkExtractor.from_config(load_config(), running_mode="image") as ex:
        assert ex.extract_frame(portrait, timestamp_ms=5, frame_index=0) is not None
        assert ex.extract_frame(portrait, timestamp_ms=5, frame_index=1) is not None


@needs_model
def test_malformed_frame_raises_instead_of_returning_none(extractor):
    with pytest.raises(ValueError):
        extractor.extract_frame(
            np.zeros((4, 4), np.uint8), timestamp_ms=0, frame_index=0
        )
