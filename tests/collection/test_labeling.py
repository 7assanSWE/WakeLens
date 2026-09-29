import pandas as pd
import pytest

from drowsiness.collection.labeling import (
    ManualLabeler,
    intervals_from_marks,
    label_table_rows,
    upsert_session_rows,
)
from drowsiness.windowing.labels import load_label_intervals

# --- intervals_from_marks ---------------------------------------------------


def test_marks_to_intervals_hand_checked():
    # 10 fps, 50 frames: unlabeled 0-4, alert 5-19, drowsy 20-34, unlabeled 35-49
    marks = [(5, 0), (20, 1), (35, None)]
    assert intervals_from_marks(marks, 50, 10) == [(500, 2000, 0), (2000, 3500, 1)]


def test_last_mark_runs_to_end_and_same_labels_merge():
    marks = [(0, 1), (10, 1), (30, 0)]
    assert intervals_from_marks(marks, 40, 10) == [(0, 3000, 1), (3000, 4000, 0)]


def test_later_mark_at_same_frame_wins():
    assert intervals_from_marks([(0, 0), (0, 1)], 10, 10) == [(0, 1000, 1)]


def test_no_marks_means_no_labels():
    assert intervals_from_marks([], 10, 10) == []


@pytest.mark.parametrize("marks", [[(10, 0)], [(-1, 0)], [(0, 2)]])
def test_invalid_marks_raise(marks):
    with pytest.raises(ValueError):
        intervals_from_marks(marks, 10, 10)


# --- upsert ----------------------------------------------------------------


def rows(session, *intervals):
    return label_table_rows("007", session, intervals)


def test_upsert_creates_then_replaces_without_duplicates(tmp_path):
    path = tmp_path / "labels.csv"
    assert upsert_session_rows(path, rows("a", (0, 1000, 0), (1000, 2000, 1))) == 0
    assert upsert_session_rows(path, rows("b", (0, 500, 0))) == 0
    # Re-label session a with a single interval.
    replaced = upsert_session_rows(path, rows("a", (0, 2000, 1)), sort_by=["start_ms"])

    assert replaced == 2
    table = load_label_intervals(path)
    assert table["subject_id"].tolist() == ["007", "007"]  # leading zeros kept
    assert table[["session_id", "start_ms", "end_ms", "label"]].values.tolist() == [
        ["a", 0, 2000, 1],
        ["b", 0, 500, 0],
    ]


def test_upsert_sessions_with_new_condition_columns(tmp_path):
    path = tmp_path / "sessions.csv"
    upsert_session_rows(
        path, [{"subject_id": "1", "session_id": "a", "lighting": "day"}]
    )
    upsert_session_rows(
        path,
        [{"subject_id": "1", "session_id": "b", "lighting": "night", "glasses": "yes"}],
    )
    table = pd.read_csv(path, dtype=str)
    assert table["lighting"].tolist() == ["day", "night"]
    assert table["glasses"].isna().tolist() == [True, False]


def test_upsert_rejects_empty_or_keyless_rows(tmp_path):
    with pytest.raises(ValueError, match="No rows"):
        upsert_session_rows(tmp_path / "x.csv", [])
    with pytest.raises(ValueError, match="key columns"):
        upsert_session_rows(tmp_path / "x.csv", [{"subject_id": "1"}])


# --- manual labeler --------------------------------------------------------


def test_manual_labeling_session():
    labeler = ManualLabeler(n_frames=100, fps=10)
    labeler.handle("0")  # alert from frame 0
    labeler.handle("l")  # +5 s -> frame 50
    assert labeler.position == 50
    labeler.handle("1")  # drowsy from 50
    for key in ("d", "d", "a"):  # -> 51
        labeler.handle(key)
    labeler.handle("u")  # unlabeled from 51... undo by marking drowsy again
    labeler.handle("1")

    assert labeler.label_at(10) == 0
    assert labeler.label_at(70) == 1
    assert labeler.handle("s") == "save"
    assert labeler.intervals() == [(0, 5000, 0), (5000, 10000, 1)]


def test_playback_and_clamping():
    labeler = ManualLabeler(n_frames=5, fps=10)
    labeler.handle("j")
    assert labeler.position == 0  # clamped at start
    labeler.handle(" ")
    for _ in range(10):
        labeler.tick()
    assert labeler.position == 4 and not labeler.playing  # paused at the end
    labeler.handle(" ")
    labeler.handle("d")  # stepping pauses playback
    assert not labeler.playing
    assert labeler.handle("q") == "quit"
    assert labeler.handle(None) is None


def test_empty_video_raises():
    with pytest.raises(ValueError):
        ManualLabeler(n_frames=0, fps=10)
