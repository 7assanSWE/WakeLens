import pytest

from drowsiness.datasets.nthu_video import (
    align_labels,
    calibration_references,
    find_recordings,
    read_frame_labels,
)


def add(root, rel, labels=None, subject=None):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    if labels is not None:
        name = f"{subject}_{path.stem}_drowsiness.txt"
        (path.parent / name).write_text(labels, encoding="utf-8")
    return path


def test_finds_recordings_with_partition_conditions_and_labels(tmp_path):
    add(tmp_path, "Training Dataset/001/glasses/yawning.avi", "0011", "001")
    add(tmp_path, "Training Dataset/001/night_noglasses/nonsleepyCombination.avi")
    add(tmp_path, "Evaluation Dataset/004/sunglasses/sleepyCombination.mp4", "1", "004")

    recs = find_recordings(tmp_path)

    assert [(r.subject_id, r.session_id, r.partition) for r in recs] == [
        ("nthuv-001", "glasses_yawning", "train"),
        ("nthuv-001", "night_noglasses_nonsleepyCombination", "train"),
        ("nthuv-004", "sunglasses_sleepyCombination", "eval"),
    ]
    assert [r.lighting for r in recs] == ["day", "night", "day"]
    assert [r.glasses for r in recs] == ["yes", "no", "sunglasses"]
    assert recs[0].label_file is not None
    assert recs[1].label_file is None


def test_calibration_uses_same_scenario_alert_recording(tmp_path):
    add(tmp_path, "T/001/glasses/nonsleepyCombination.avi")
    add(tmp_path, "T/001/glasses/yawning.avi")
    add(tmp_path, "T/001/night_glasses/yawning.avi")
    refs = calibration_references(find_recordings(tmp_path))
    assert refs == {
        ("nthuv-001", "glasses_nonsleepyCombination"): "glasses_nonsleepyCombination",
        ("nthuv-001", "glasses_yawning"): "glasses_nonsleepyCombination",
    }


def test_read_and_align_labels(tmp_path):
    path = tmp_path / "x_drowsiness.txt"
    path.write_text("0011\n10\n", encoding="utf-8")
    assert read_frame_labels(path) == [0, 0, 1, 1, 1, 0]
    assert align_labels([0, 1, 1], 3, tolerance=0) == [0, 1, 1]
    assert align_labels([0, 1, 1, 1], 3, tolerance=1) == [0, 1, 1]
    with pytest.raises(ValueError, match="misaligned"):
        align_labels([0, 1, 1, 1], 3, tolerance=0)
    path.write_text("01x", encoding="utf-8")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        read_frame_labels(path)


def test_rejects_subject_in_both_partitions(tmp_path):
    add(tmp_path, "Training Dataset/001/glasses/yawning.avi")
    add(tmp_path, "Evaluation Dataset/001/noglasses/yawning.avi")
    with pytest.raises(ValueError, match="both partitions"):
        find_recordings(tmp_path)
