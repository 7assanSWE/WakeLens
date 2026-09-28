import cv2
import numpy as np
import pytest
from matplotlib import cbook

from drowsiness.config import load_config, require, resolve_path
from drowsiness.features.geometry import (
    ear,
    frame_features,
    head_pose,
    mar,
    rotation_matrix,
)
from drowsiness.landmarks.extractor import LandmarkExtractor

MODEL_PATH = resolve_path(require(load_config(), "landmarks.model_path"))
needs_model = pytest.mark.skipif(
    not MODEL_PATH.is_file(), reason="run scripts/download_models.py"
)

# p1..p6: corners 4 apart, both vertical pairs 2 apart -> EAR = (2 + 2) / (2 * 4)
OPEN_EYE = np.array([[0, 0], [1, 1], [3, 1], [4, 0], [3, -1], [1, -1]], float)


def rotate2d(points: np.ndarray, degrees: float) -> np.ndarray:
    t = np.radians(degrees)
    r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return points @ r.T


# --- EAR -------------------------------------------------------------------


def test_ear_open_eye_hand_checked():
    assert ear(OPEN_EYE) == pytest.approx(0.5)


def test_ear_asymmetric_lids_hand_checked():
    # vertical pairs 1.0 and 2.0 apart, width 4 -> (1 + 2) / 8
    eye = np.array([[0, 0], [1, 0.5], [3, 1.5], [4, 0], [3, -0.5], [1, -0.5]], float)
    assert ear(eye) == pytest.approx(0.375)


def test_ear_closed_eye_is_zero():
    closed = OPEN_EYE.copy()
    closed[:, 1] = 0
    assert ear(closed) == 0.0


def test_ear_is_scale_translation_and_rotation_invariant():
    moved = rotate2d(OPEN_EYE * 37.0, 25) + [300, 120]
    assert ear(moved) == pytest.approx(0.5)


def test_ear_ignores_z():
    with_z = np.column_stack([OPEN_EYE, [5, -9, 3, 0, 7, -2]])
    assert ear(with_z) == pytest.approx(0.5)


def test_ear_rejects_bad_input():
    with pytest.raises(ValueError, match="6 points"):
        ear(OPEN_EYE[:5])
    with pytest.raises(ValueError, match="Degenerate"):
        ear(np.zeros((6, 2)))


# --- MAR -------------------------------------------------------------------


def test_mar_hand_checked():
    # corners 6 apart; vertical pairs (1,7), (2,6), (3,5) open by 1, 3, 2
    # -> mean opening 2, MAR = 2 / 6
    mouth = np.array(
        [
            [0, 0],
            [1.5, 0.5],
            [3, 1.5],
            [4.5, 1],
            [6, 0],
            [4.5, -1],
            [3, -1.5],
            [1.5, -0.5],
        ]
    )
    assert mar(mouth) == pytest.approx(1 / 3)


def test_mar_closed_mouth_is_zero():
    mouth = np.array(
        [[0, 0], [1.5, 0], [3, 0], [4.5, 0], [6, 0], [4.5, 0], [3, 0], [1.5, 0]]
    )
    assert mar(mouth) == 0.0


def test_mar_rejects_bad_input():
    with pytest.raises(ValueError, match="8 points"):
        mar(np.zeros((6, 2)))
    with pytest.raises(ValueError, match="Degenerate"):
        mar(np.zeros((8, 2)))


# --- head pose -------------------------------------------------------------


def test_identity_is_zero_pose():
    assert head_pose(np.eye(4)) == pytest.approx((0.0, 0.0, 0.0))


def test_pure_yaw_hand_checked():
    # 30 degrees about +y: forward axis (0, 0, 1) turns to (sin 30, 0, cos 30)
    r = np.array([[np.sqrt(3) / 2, 0, 0.5], [0, 1, 0], [-0.5, 0, np.sqrt(3) / 2]])
    assert head_pose(r) == pytest.approx((30.0, 0.0, 0.0))


def test_pure_pitch_hand_checked():
    # 20 degrees about +x: forward axis tips toward -y (face points down)
    c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
    r = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    assert head_pose(r) == pytest.approx((0.0, 20.0, 0.0))


def test_pure_roll_hand_checked():
    c, s = np.cos(np.radians(-10)), np.sin(np.radians(-10))
    r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    assert head_pose(r) == pytest.approx((0.0, 0.0, -10.0))


@pytest.mark.parametrize(
    "angles", [(25, -15, 8), (-40, 30, -20), (5, 60, 45), (-80, -10, 170)]
)
def test_combined_angles_round_trip(angles):
    assert head_pose(rotation_matrix(*angles)) == pytest.approx(angles, abs=1e-9)


def test_scale_and_translation_are_ignored():
    m = np.eye(4)
    m[:3, :3] = 2.5 * rotation_matrix(10, 20, 30)
    m[:3, 3] = [1, -6, -40]
    assert head_pose(m) == pytest.approx((10, 20, 30))


def test_head_pose_rejects_bad_input():
    with pytest.raises(ValueError, match="4x4 or 3x3"):
        head_pose(np.eye(2))
    with pytest.raises(ValueError, match="non-finite"):
        head_pose(np.full((3, 3), np.nan))


# --- real model ------------------------------------------------------------


@pytest.fixture(scope="module")
def portrait_features():
    img = cv2.imread(str(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False)))
    h, w = img.shape[:2]
    variants = {
        "original": img,
        "ccw15": cv2.warpAffine(
            img, cv2.getRotationMatrix2D((w / 2, h / 2), 15, 1), (w, h)
        ),
        "mirror": cv2.flip(img, 1),
    }
    with LandmarkExtractor.from_config(load_config(), running_mode="image") as ex:
        return {
            k: frame_features(ex.extract_frame(v, 0, 0)) for k, v in variants.items()
        }


@needs_model
def test_real_face_has_open_eyes_and_closed_mouth(portrait_features):
    f = portrait_features["original"]
    assert 0.2 < f["ear_left"] < 0.45
    assert 0.2 < f["ear_right"] < 0.45
    assert f["ear"] == pytest.approx((f["ear_left"] + f["ear_right"]) / 2)
    assert f["mar"] < 0.1


@needs_model
def test_counterclockwise_image_rotation_increases_roll(portrait_features):
    delta = portrait_features["ccw15"]["roll"] - portrait_features["original"]["roll"]
    assert delta == pytest.approx(15, abs=4)


@needs_model
def test_mirroring_negates_yaw_and_roll_but_not_pitch(portrait_features):
    a, b = portrait_features["original"], portrait_features["mirror"]
    assert a["roll"] + b["roll"] == pytest.approx(0, abs=3)
    assert a["yaw"] + b["yaw"] == pytest.approx(0, abs=3)
    assert a["pitch"] == pytest.approx(b["pitch"], abs=3)
