import numpy as np
import pandas as pd
import pytest

from drowsiness.windowing.labels import (
    frame_labels,
    load_calibration_map,
    load_label_intervals,
    load_sessions,
)

NAN = np.nan


def test_load_calibration_map(tmp_path):
    path = tmp_path / "calibration.csv"
    path.write_text(
        "subject_id,session_id,calibration_session_id\n"
        "001,glasses_yawning,glasses_alert\n"
        "001,glasses_alert,glasses_alert\n",
        encoding="utf-8",
    )
    assert load_calibration_map(path) == {
        ("001", "glasses_yawning"): "glasses_alert",
        ("001", "glasses_alert"): "glasses_alert",
    }


def test_calibration_map_rejects_duplicates_and_missing_columns(tmp_path):
    dup = tmp_path / "dup.csv"
    dup.write_text(
        "subject_id,session_id,calibration_session_id\n1,a,b\n1,a,c\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="listed twice"):
        load_calibration_map(dup)
    bad = tmp_path / "bad.csv"
    bad.write_text("subject_id,session_id\n1,a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        load_calibration_map(bad)


def write(tmp_path, name: str, text: str):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def intervals(*rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["start_ms", "end_ms", "label"])


# --- frame_labels ----------------------------------------------------------


def test_frame_labels_hand_checked():
    t = np.arange(8) * 100  # 0 .. 700 ms
    labels = frame_labels(t, intervals((100, 300, 0), (500, 700, 1)))
    # end is exclusive: 300 and 700 are not covered
    np.testing.assert_array_equal(labels, [NAN, 0, 0, NAN, NAN, 1, 1, NAN])


def test_overlapping_intervals_with_same_label_are_fine():
    labels = frame_labels(np.arange(4) * 100, intervals((0, 300, 1), (100, 400, 1)))
    np.testing.assert_array_equal(labels, [1, 1, 1, 1])


def test_conflicting_overlap_raises():
    with pytest.raises(ValueError, match="Conflicting labels at 200 ms"):
        frame_labels(np.arange(4) * 100, intervals((0, 300, 0), (200, 400, 1)))


def test_no_intervals_means_unlabeled():
    assert np.isnan(frame_labels(np.arange(3), intervals())).all()


# --- files -----------------------------------------------------------------


def test_load_label_intervals_keeps_ids_as_strings(tmp_path):
    path = write(
        tmp_path,
        "labels.csv",
        "subject_id,session_id,start_ms,end_ms,label\n001,01,0,5000,0\n001,01,5000,9000,1\n",
    )
    table = load_label_intervals(path)
    assert table["subject_id"].tolist() == ["001", "001"]  # leading zeros kept
    assert table["label"].tolist() == [0, 1]


@pytest.mark.parametrize(
    "body, match",
    [
        ("subject_id,session_id,start_ms,label\n1,a,0,1\n", "missing columns"),
        ("subject_id,session_id,start_ms,end_ms,label\n1,a,0,10,2\n", "0 or 1"),
        (
            "subject_id,session_id,start_ms,end_ms,label\n1,a,10,10,1\n",
            "end_ms <= start_ms",
        ),
    ],
)
def test_invalid_label_files_raise(tmp_path, body, match):
    with pytest.raises(ValueError, match=match):
        load_label_intervals(write(tmp_path, "labels.csv", body))


def test_load_sessions(tmp_path):
    path = write(
        tmp_path,
        "sessions.csv",
        "subject_id,session_id,lighting,glasses\n001,a,day,no\n001,b,night,yes\n",
    )
    table = load_sessions(path)
    assert table.set_index("session_id").loc["b", "lighting"] == "night"


def test_duplicate_sessions_raise(tmp_path):
    path = write(tmp_path, "sessions.csv", "subject_id,session_id\n1,a\n1,a\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_sessions(path)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_sessions(tmp_path / "nope.csv")
