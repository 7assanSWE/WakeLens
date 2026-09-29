import numpy as np
import pandas as pd
import pytest

from drowsiness.collection.protocol import label_rows, load_protocol, schedule
from drowsiness.config import PROJECT_ROOT, load_config
from drowsiness.windowing.labels import frame_labels

DEFAULT = PROJECT_ROOT / "configs" / "protocols" / "basic_v1.yaml"


def write(tmp_path, text: str):
    path = tmp_path / "p.yaml"
    path.write_text(text, encoding="utf-8")
    return path


SMALL = """
name: small
segments:
  - {name: calibration, label: 0, duration_s: 2, prompt: look ahead}
  - {name: blinks, label: 1, duration_s: 1.5, prompt: blink slowly}
  - {name: recovery, label: 0, duration_s: 1, prompt: wake up}
"""


def test_default_protocol_is_valid_for_the_default_config():
    calibration_s = load_config()["calibration"]["duration_s"]
    protocol = load_protocol(DEFAULT, calibration_s)
    assert protocol.name == "basic_v1"
    assert protocol.segments[0].name == "calibration"
    assert protocol.duration_s == 220
    assert {s.label for s in protocol.segments} == {0, 1}


def test_schedule_hand_checked(tmp_path):
    protocol = load_protocol(write(tmp_path, SMALL), calibration_s=2)
    # 30 fps: 0-2 s, 2-3.5 s, 3.5-4.5 s -> frames 0-60, 60-105, 105-135
    bounds = [
        (s.segment.name, s.start_frame, s.stop_frame) for s in schedule(protocol, 30)
    ]
    assert bounds == [
        ("calibration", 0, 60),
        ("blinks", 60, 105),
        ("recovery", 105, 135),
    ]


def test_schedule_tiles_without_gaps_at_odd_fps(tmp_path):
    protocol = load_protocol(write(tmp_path, SMALL), calibration_s=2)
    scheduled = schedule(protocol, 29.97)
    for a, b in zip(scheduled, scheduled[1:], strict=False):
        assert a.stop_frame == b.start_frame
    assert scheduled[-1].stop_frame == round(4.5 * 29.97)


def test_label_rows_align_with_phase1_frame_timestamps(tmp_path):
    protocol = load_protocol(write(tmp_path, SMALL), calibration_s=2)
    recorded = [
        {
            "label": s.segment.label,
            "start_frame": s.start_frame,
            "stop_frame": s.stop_frame,
        }
        for s in schedule(protocol, 30)
    ]
    rows = label_rows("s01", "day1", recorded, fps=30)

    assert [(r["start_ms"], r["end_ms"], r["label"]) for r in rows] == [
        (0, 2000, 0),
        (2000, 3500, 1),
        (3500, 4500, 0),
    ]
    # Every one of the 135 frames gets exactly its segment's label.
    t = np.array([round(i * 1000 / 30) for i in range(135)])
    labels = frame_labels(t, pd.DataFrame(rows))
    np.testing.assert_array_equal(labels, [0] * 60 + [1] * 45 + [0] * 30)


def test_label_rows_skip_empty_segments():
    segments = [
        {"label": 0, "start_frame": 0, "stop_frame": 10},
        {"label": 1, "start_frame": 10, "stop_frame": 10},  # stopped before it began
    ]
    assert len(label_rows("s", "x", segments, fps=10)) == 1


@pytest.mark.parametrize(
    "text, calibration_s, match",
    [
        ("name: x\nsegments: []\n", 2, "non-empty"),
        ("name: x\nsegments:\n  - {name: calibration, label: 0}\n", 2, "missing"),
        (SMALL.replace("label: 1", "label: 2"), 2, "0 or 1"),
        (SMALL.replace("duration_s: 1.5", "duration_s: 0"), 2, "duration_s > 0"),
        (SMALL.replace("name: calibration", "name: warmup"), 2, "first segment"),
        (SMALL, 30, "calibration.duration_s"),
        (SMALL.replace("name: recovery", "name: blinks"), 2, "unique"),
    ],
)
def test_invalid_protocols_raise(tmp_path, text, calibration_s, match):
    with pytest.raises(ValueError, match=match):
        load_protocol(write(tmp_path, text), calibration_s)


def test_missing_protocol_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_protocol(tmp_path / "nope.yaml", 30)
