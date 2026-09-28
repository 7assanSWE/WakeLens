import logging
from pathlib import Path

import cv2
import numpy as np
import pytest
from matplotlib import cbook

from drowsiness.config import load_config, require, resolve_path
from drowsiness.landmarks.extractor import FrameLandmarks, LandmarkExtractor
from drowsiness.landmarks.indices import LANDMARK_SUBSET
from drowsiness.landmarks.video import extract_video, frame_timestamp_ms

MODEL_PATH = resolve_path(require(load_config(), "landmarks.model_path"))
WHITE = np.full((48, 64, 3), 255, dtype=np.uint8)
BLACK = np.zeros((48, 64, 3), dtype=np.uint8)


def write_video(path: Path, frames: list[np.ndarray], fps: float = 30.0) -> Path:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
    )
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


class BrightFrameExtractor:
    """Fake extractor: 'detects' a face in bright frames only."""

    def __init__(self):
        self.calls: list[tuple[int, int]] = []

    def extract_frame(self, frame, timestamp_ms, frame_index):
        self.calls.append((frame_index, timestamp_ms))
        if frame.mean() < 128:
            return None
        return FrameLandmarks(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            image_width=frame.shape[1],
            image_height=frame.shape[0],
            points=np.zeros((len(LANDMARK_SUBSET), 3)),
            transform=np.eye(4),
            detection_confidence=None,
        )


@pytest.mark.parametrize(
    "index, fps, expected", [(0, 30, 0), (1, 30, 33), (3, 30, 100), (5, 25, 200)]
)
def test_frame_timestamp_ms(index, fps, expected):
    assert frame_timestamp_ms(index, fps) == expected


def test_counts_detections_and_failures(tmp_path):
    pattern = [WHITE, BLACK, WHITE, BLACK, BLACK, WHITE, BLACK, BLACK, WHITE, BLACK]
    video = write_video(tmp_path / "v.avi", pattern)
    extractor = BrightFrameExtractor()

    table, stats = extract_video(video, extractor)

    assert stats.decoded_frames == 10
    assert stats.detected_frames == 4
    assert stats.failed_frames == 6
    assert stats.failure_rate == pytest.approx(0.6)
    assert stats.fps == pytest.approx(30.0)
    assert list(table["frame_index"]) == [0, 2, 5, 8]
    assert list(table["timestamp_ms"]) == [0, 67, 167, 267]
    # Every decoded frame is passed to the extractor, in order.
    assert [i for i, _ in extractor.calls] == list(range(10))


def test_fps_override_changes_timestamps(tmp_path):
    video = write_video(tmp_path / "v.avi", [WHITE] * 3)
    table, stats = extract_video(video, BrightFrameExtractor(), fps=10.0)
    assert stats.fps == 10.0
    assert list(table["timestamp_ms"]) == [0, 100, 200]


def test_high_failure_rate_logs_warning(tmp_path, caplog):
    video = write_video(tmp_path / "v.avi", [WHITE] + [BLACK] * 4)
    with caplog.at_level(logging.INFO, logger="drowsiness.landmarks.video"):
        extract_video(video, BrightFrameExtractor(), warn_failure_rate=0.5)
    record = caplog.records[-1]
    assert record.levelno == logging.WARNING
    assert "1/5" in record.getMessage()


def test_low_failure_rate_logs_info(tmp_path, caplog):
    video = write_video(tmp_path / "v.avi", [WHITE] * 4 + [BLACK])
    with caplog.at_level(logging.INFO, logger="drowsiness.landmarks.video"):
        extract_video(video, BrightFrameExtractor(), warn_failure_rate=0.5)
    assert caplog.records[-1].levelno == logging.INFO


def test_no_detections_gives_empty_table_not_error(tmp_path):
    video = write_video(tmp_path / "v.avi", [BLACK] * 3)
    table, stats = extract_video(video, BrightFrameExtractor())
    assert len(table) == 0
    assert stats.failure_rate == 1.0


def test_stats_to_dict_includes_derived_fields(tmp_path):
    video = write_video(tmp_path / "v.avi", [WHITE, BLACK])
    _, stats = extract_video(video, BrightFrameExtractor())
    d = stats.to_dict()
    assert d["failed_frames"] == 1
    assert d["failure_rate"] == 0.5
    assert d["decoded_frames"] == 2


def test_missing_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_video(tmp_path / "nope.avi", BrightFrameExtractor())


def test_unreadable_video_raises(tmp_path):
    bogus = tmp_path / "bogus.avi"
    bogus.write_text("not a video", encoding="utf-8")
    with pytest.raises(ValueError):
        extract_video(bogus, BrightFrameExtractor())


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="run scripts/download_models.py")
def test_real_model_on_mixed_video(tmp_path):
    portrait = cv2.imread(
        str(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    )
    black = np.zeros_like(portrait)
    video = write_video(
        tmp_path / "mixed.avi", [black] * 3 + [portrait] * 5 + [black] * 2
    )

    with LandmarkExtractor.from_config(load_config()) as extractor:
        table, stats = extract_video(video, extractor)

    assert stats.decoded_frames == 10
    assert stats.detected_frames == 5
    assert list(table["frame_index"]) == [3, 4, 5, 6, 7]
