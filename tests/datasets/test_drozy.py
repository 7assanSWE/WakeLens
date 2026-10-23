import pytest

from drowsiness.datasets.drozy import (
    DrozySession,
    calibration_references,
    find_sessions,
    parse_kss,
)

KSS = "3 6 7\n0 4 9\n"


def test_parse_kss_skips_missing_rating():
    assert parse_kss(KSS) == {
        ("01", 1): 3,
        ("01", 2): 6,
        ("01", 3): 7,
        ("02", 2): 4,
        ("02", 3): 9,
    }


@pytest.mark.parametrize("text", ["3 6\n", "3 6 x\n", "3 6 10\n"])
def test_parse_kss_rejects_malformed(text):
    with pytest.raises(ValueError):
        parse_kss(text)


def test_find_sessions_pairs_videos_with_ratings():
    members = [
        "DROZY/videos_i8/1-1.mp4",
        "DROZY/videos_i8/1-3.mp4",
        "DROZY/videos_i8/2-1.mp4",  # no rating (like test 7-1)
        "DROZY/timestamps/1-1.txt",
        "DROZY/videos_i8/._1-2.mp4",
    ]
    sessions, problems = find_sessions(members, parse_kss(KSS))
    assert [(s.subject_id, s.session_id, s.kss) for s in sessions] == [
        ("01", "test1", 3),
        ("01", "test3", 7),
    ]
    assert problems == ["no KSS rating for DROZY/videos_i8/2-1.mp4"]


def test_lighting_and_label_rule():
    rested = DrozySession("01", 1, 3, "m")
    night = DrozySession("01", 3, 7, "m")
    assert (rested.lighting, night.lighting) == ("day", "night")
    assert (rested.label(7), night.label(7)) == (0, 1)
    assert DrozySession("01", 2, 6, "m").label(7) == 0


def test_calibration_on_test1_only_when_it_exists():
    sessions = [
        DrozySession("01", 1, 3, "m"),
        DrozySession("01", 2, 6, "m"),
        DrozySession("07", 2, 4, "m"),
    ]
    assert calibration_references(sessions) == {
        ("01", "test1"): "test1",
        ("01", "test2"): "test1",
    }
