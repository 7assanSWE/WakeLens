import numpy as np
import pandas as pd
import pytest

from drowsiness.landmarks.extractor import FrameLandmarks
from drowsiness.landmarks.indices import LANDMARK_SUBSET
from drowsiness.landmarks.table import (
    COLUMNS,
    frames_to_table,
    landmark_table_path,
    read_landmark_table,
    table_to_frames,
    write_landmark_table,
)


def make_frame(index: int, confidence: float | None = None) -> FrameLandmarks:
    rng = np.random.default_rng(index)
    return FrameLandmarks(
        frame_index=index,
        timestamp_ms=index * 33,
        image_width=640,
        image_height=480,
        points=rng.uniform(0, 480, size=(len(LANDMARK_SUBSET), 3)),
        transform=rng.normal(size=(4, 4)),
        detection_confidence=confidence,
    )


def assert_frames_equal(a: FrameLandmarks, b: FrameLandmarks) -> None:
    assert (a.frame_index, a.timestamp_ms) == (b.frame_index, b.timestamp_ms)
    assert (a.image_width, a.image_height) == (b.image_width, b.image_height)
    assert a.detection_confidence == b.detection_confidence
    np.testing.assert_array_equal(a.points, b.points)
    np.testing.assert_array_equal(a.transform, b.transform)


def test_table_has_one_row_per_frame_and_expected_columns():
    table = frames_to_table([make_frame(0), make_frame(3)])
    assert list(table.columns) == list(COLUMNS)
    assert list(table["frame_index"]) == [0, 3]
    assert len(COLUMNS) == 5 + 3 * len(LANDMARK_SUBSET) + 16


def test_landmark_columns_hold_the_right_values():
    frame = make_frame(2)
    table = frames_to_table([frame])
    index = LANDMARK_SUBSET[4]
    assert table.loc[0, f"lm{index}_y"] == frame.points[4, 1]
    assert table.loc[0, "pose_m12"] == frame.transform[1, 2]


def test_missing_confidence_becomes_nan_and_back_to_none():
    table = frames_to_table([make_frame(0, None), make_frame(1, 0.9)])
    assert np.isnan(table.loc[0, "detection_confidence"])
    frames = table_to_frames(table)
    assert frames[0].detection_confidence is None
    assert frames[1].detection_confidence == 0.9


def test_empty_input_gives_empty_table_with_all_columns():
    table = frames_to_table([])
    assert len(table) == 0
    assert list(table.columns) == list(COLUMNS)
    assert table_to_frames(table) == []


def test_parquet_round_trip(tmp_path):
    frames = [make_frame(0), make_frame(1, 0.5), make_frame(5)]
    path = write_landmark_table(frames_to_table(frames), tmp_path / "a" / "s.parquet")
    table = read_landmark_table(path)
    assert table["frame_index"].dtype == np.int64
    for original, restored in zip(frames, table_to_frames(table), strict=True):
        assert_frames_equal(original, restored)


def test_missing_columns_raise(tmp_path):
    bad = pd.DataFrame({"frame_index": [0]})
    with pytest.raises(ValueError, match="missing columns"):
        table_to_frames(bad)
    bad.to_parquet(tmp_path / "bad.parquet")
    with pytest.raises(ValueError, match="missing columns"):
        read_landmark_table(tmp_path / "bad.parquet")


def test_read_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_landmark_table(tmp_path / "nope.parquet")


def test_landmark_table_path_layout(tmp_path):
    config = {"paths": {"processed_dir": str(tmp_path)}}
    path = landmark_table_path(config, "nthu_ddd", "001", "night_yawning")
    assert path == tmp_path / "nthu_ddd" / "001" / "night_yawning.parquet"


@pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "a\\b"])
def test_landmark_table_path_rejects_bad_names(tmp_path, bad):
    config = {"paths": {"processed_dir": str(tmp_path)}}
    with pytest.raises(ValueError, match="Invalid subject"):
        landmark_table_path(config, "ds", bad, "s")
