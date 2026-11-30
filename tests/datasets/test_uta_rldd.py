import pytest

from drowsiness.datasets.uta_rldd import (
    calibration_references,
    find_videos,
    official_folds,
    subject_key,
)


def make_tree(root, layout):
    """layout: {"Fold1_part1": {"01": ["0.mov", "10.MOV"]}}"""
    for fold, subjects in layout.items():
        for subject, files in subjects.items():
            folder = root / fold / subject
            folder.mkdir(parents=True)
            for name in files:
                (folder / name).write_bytes(b"")
    return root


def test_finds_videos_with_levels_labels_and_folds(tmp_path):
    root = make_tree(
        tmp_path,
        {
            "Fold1_part1": {"01": ["0.mov", "5.mp4", "10.MOV"]},
            "Fold1_part2": {"02": ["0.m4v", "10.mov", "notes.txt"]},
            "Fold2_part1": {"13": ["0.mov", "10.mov"]},
        },
    )
    videos = find_videos(root)

    assert [(v.subject_id, v.session_id, v.fold) for v in videos] == [
        ("uta-01", "level0", 1),
        ("uta-01", "level5", 1),
        ("uta-01", "level10", 1),
        ("uta-02", "level0", 1),
        ("uta-02", "level10", 1),
        ("uta-13", "level0", 2),
        ("uta-13", "level10", 2),
    ]
    by_level = {v.level: v for v in videos if v.subject_id == "uta-01"}
    assert by_level[0].label == 0
    assert by_level[10].label == 1
    assert by_level[5].label is None  # low vigilance stays out of the binary task
    assert by_level[5].vigilance == "low"
    assert official_folds(videos) == {"1": ["uta-01", "uta-02"], "2": ["uta-13"]}


def test_every_session_calibrates_on_the_alert_video(tmp_path):
    root = make_tree(
        tmp_path,
        {"Fold1_part1": {"01": ["0.mov", "10.mov"], "03": ["10.mov"]}},
    )
    refs = calibration_references(find_videos(root))
    assert refs == {("uta-01", "level0"): "level0", ("uta-01", "level10"): "level0"}


def test_subject_filter_accepts_plain_and_prefixed_ids(tmp_path):
    root = make_tree(
        tmp_path,
        {"Fold1_part1": {"01": ["0.mov"], "02": ["0.mov"], "03": ["0.mov"]}},
    )
    subjects = {v.subject_id for v in find_videos(root, ["01", "uta-03"])}
    assert subjects == {"uta-01", "uta-03"}


def test_rejects_unexpected_names_and_subjects_in_two_folds(tmp_path):
    make_tree(tmp_path / "a", {"Fold1_part1": {"01": ["7.mov"]}})
    with pytest.raises(ValueError, match="expected 0, 5 or 10"):
        find_videos(tmp_path / "a")
    make_tree(
        tmp_path / "b",
        {"Fold1_part1": {"01": ["0.mov"]}, "Fold2_part1": {"01": ["10.mov"]}},
    )
    with pytest.raises(ValueError, match="fold 1 and 2"):
        find_videos(tmp_path / "b")
    with pytest.raises(FileNotFoundError):
        find_videos(tmp_path / "a" / "Fold1_part1")


def test_subject_key():
    assert subject_key("07") == "uta-07"
