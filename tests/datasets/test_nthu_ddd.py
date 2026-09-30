from pathlib import Path

import pytest

from drowsiness.datasets.nthu_ddd import (
    calibration_references,
    collect_sequences,
    label_intervals,
    parse_frame_name,
)


def frame(subject, scenario, behavior, n, label, folder="notdrowsy"):
    return Path(folder) / f"{subject}_{scenario}_{behavior}_{n}_{label}.jpg"


def test_parse_frame_name():
    assert parse_frame_name("001_glasses_sleepyCombination_42_drowsy.jpg") == {
        "subject_id": "001",
        "scenario": "glasses",
        "behavior": "sleepyCombination",
        "frame": 42,
        "label": 1,
    }
    night = parse_frame_name("018_night_noglasses_yawning_7_notdrowsy.jpg")
    assert (night["scenario"], night["label"]) == ("night_noglasses", 0)
    assert parse_frame_name("readme.txt") is None


def test_sequences_are_ordered_by_frame_number_not_name():
    # "10" sorts before "2" as text; the sequence must still be 0, 1, 2, ..., 10.
    paths = [frame("001", "glasses", "yawning", n, "notdrowsy") for n in range(11)]
    paths.reverse()
    (seq,) = collect_sequences(paths)

    assert [p.name.split("_")[3] for p in seq.frames] == [str(n) for n in range(11)]
    assert seq.session_id == "glasses_yawning"
    assert (seq.lighting, seq.glasses) == ("day", "yes")


def test_per_frame_labels_follow_the_frames():
    paths = [
        frame("002", "noglasses", "yawning", 0, "notdrowsy"),
        frame("002", "noglasses", "yawning", 1, "drowsy", "drowsy/yawning"),
        frame("002", "noglasses", "yawning", 2, "drowsy", "drowsy/yawning"),
    ]
    (seq,) = collect_sequences(paths)
    assert seq.labels == (0, 1, 1)
    assert seq.glasses == "no"


def test_night_scenarios_are_tagged_night():
    (seq,) = collect_sequences([frame("009", "night_glasses", "yawning", 0, "drowsy")])
    assert (seq.lighting, seq.glasses) == ("night", "yes")


def test_several_sequences_are_kept_apart_and_sorted():
    paths = [
        frame("002", "glasses", "yawning", 0, "drowsy"),
        frame("001", "noglasses", "yawning", 0, "drowsy"),
        frame("001", "glasses", "yawning", 0, "drowsy"),
    ]
    keys = [(s.subject_id, s.session_id) for s in collect_sequences(paths)]
    assert keys == [
        ("001", "glasses_yawning"),
        ("001", "noglasses_yawning"),
        ("002", "glasses_yawning"),
    ]


@pytest.mark.parametrize(
    "paths, match",
    [
        ([Path("x/readme.txt")], "Unrecognized"),
        ([frame("1", "g", "yawning", 1, "drowsy")], "not contiguous"),
        (
            [
                frame("1", "g", "yawning", 0, "drowsy"),
                frame("1", "g", "yawning", 0, "drowsy", "d"),
            ],
            "Duplicate",
        ),
    ],
)
def test_bad_archives_raise(paths, match):
    with pytest.raises(ValueError, match=match):
        collect_sequences(paths)


def test_label_intervals_hand_checked():
    # 30 fps: frames 0-2 alert, 3-6 drowsy, 7 alert
    assert label_intervals([0, 0, 0, 1, 1, 1, 1, 0], fps=30) == [
        (0, 100, 0),
        (100, 233, 1),
        (233, 267, 0),
    ]


def test_calibration_references_use_the_alert_recording():
    paths = [
        frame("001", "glasses", "nonsleepyCombination", 0, "notdrowsy"),
        frame("001", "glasses", "yawning", 0, "drowsy"),
        frame("001", "noglasses", "yawning", 0, "drowsy"),  # no alert recording
    ]
    refs = calibration_references(collect_sequences(paths))
    assert refs == {
        ("001", "glasses_nonsleepyCombination"): "glasses_nonsleepyCombination",
        ("001", "glasses_yawning"): "glasses_nonsleepyCombination",
    }
