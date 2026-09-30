import cv2
import numpy as np
import pytest
from matplotlib import cbook

from drowsiness.config import load_config, require, resolve_path
from drowsiness.landmarks.extractor import FrameLandmarks, LandmarkExtractor
from drowsiness.landmarks.indices import LANDMARK_SUBSET
from drowsiness.landmarks.video import extract_image_sequence

MODEL_PATH = resolve_path(require(load_config(), "landmarks.model_path"))
WHITE = np.full((48, 64, 3), 255, np.uint8)
BLACK = np.zeros((48, 64, 3), np.uint8)


class BrightFrameExtractor:
    def __init__(self):
        self.calls = []

    def extract_frame(self, frame, timestamp_ms, frame_index):
        self.calls.append((frame_index, timestamp_ms))
        if frame.mean() < 128:
            return None
        return FrameLandmarks(
            frame_index,
            timestamp_ms,
            frame.shape[1],
            frame.shape[0],
            np.zeros((len(LANDMARK_SUBSET), 3)),
            np.eye(4),
            None,
        )


def write_images(tmp_path, frames):
    paths = []
    for i, frame in enumerate(frames):
        path = tmp_path / f"frame_{i}.png"  # PNG: lossless, exact pixels
        cv2.imwrite(str(path), frame)
        paths.append(path)
    return paths


def test_extracts_in_list_order_with_fps_timestamps(tmp_path):
    paths = write_images(tmp_path, [WHITE, BLACK, WHITE, WHITE, BLACK])
    extractor = BrightFrameExtractor()

    table, stats = extract_image_sequence(paths, extractor, fps=30, source="seq.txt")

    assert extractor.calls == [(0, 0), (1, 33), (2, 67), (3, 100), (4, 133)]
    assert list(table["frame_index"]) == [0, 2, 3]
    assert (stats.decoded_frames, stats.detected_frames) == (5, 3)
    assert stats.reported_frame_count == 5
    assert stats.video_path == "seq.txt"
    assert stats.fps == 30


def test_corrupt_image_raises_instead_of_skipping(tmp_path):
    paths = write_images(tmp_path, [WHITE, WHITE])
    paths[1].write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Could not decode"):
        extract_image_sequence(paths, BrightFrameExtractor(), fps=30, source="s")


@pytest.mark.parametrize(
    "paths, fps, match", [([], 30, "No frames"), (["x"], 0, "fps")]
)
def test_invalid_input_raises(paths, fps, match):
    with pytest.raises(ValueError, match=match):
        extract_image_sequence(paths, BrightFrameExtractor(), fps=fps, source="s")


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="run scripts/download_models.py")
def test_real_model_on_jpeg_sequence(tmp_path):
    portrait = cv2.imread(
        str(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    )
    paths = []
    for i, frame in enumerate([np.zeros_like(portrait)] * 2 + [portrait] * 4):
        path = tmp_path / f"{i}.jpg"
        cv2.imwrite(str(path), frame)
        paths.append(path)
    with LandmarkExtractor.from_config(load_config()) as extractor:
        table, stats = extract_image_sequence(paths, extractor, fps=30, source="s")
    assert list(table["frame_index"]) == [2, 3, 4, 5]
    assert stats.failure_rate == pytest.approx(2 / 6)
