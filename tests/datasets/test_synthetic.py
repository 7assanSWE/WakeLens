import json

import numpy as np
import pandas as pd
import pytest

from drowsiness.calibration.baseline import calibrate_stream
from drowsiness.datasets.synthetic import (
    generate_dataset,
    generate_session,
    write_dataset,
)
from drowsiness.windowing.labels import load_label_intervals, load_sessions

PHASE2_COLUMNS = {
    "frame_index",
    "timestamp_ms",
    "face_detected",
    "ear_left",
    "ear_right",
    "ear",
    "mar",
    "yaw",
    "pitch",
    "roll",
    "held",
    "eye_state",
    "closure_duration_s",
}


def drowsy_session(seed: int = 0, lighting: str = "day"):
    return generate_session(
        np.random.default_rng(seed),
        "syn000",
        "drowsy",
        baseline_ear=0.3,
        duration_s=180,
        fps=10,
        drowsy_from_s=60,
        lighting=lighting,
    )


def test_session_has_phase2_columns_and_one_row_per_frame():
    s = drowsy_session()
    assert set(s.stream.columns) == PHASE2_COLUMNS
    assert len(s.stream) == 1800
    assert s.stream["frame_index"].tolist() == list(range(1800))


def test_drowsy_period_looks_drowsy():
    s = drowsy_session()
    alert = s.stream[s.stream["timestamp_ms"] < 60_000]
    drowsy = s.stream[s.stream["timestamp_ms"] >= 60_000]
    assert drowsy["ear"].median() < 0.85 * alert["ear"].median()
    assert (drowsy["eye_state"] == "closed").mean() > (
        alert["eye_state"] == "closed"
    ).mean()
    assert drowsy["closure_duration_s"].max() >= 1.0  # at least one microsleep
    assert drowsy["mar"].max() > 0.5  # at least one yawn
    assert drowsy["pitch"].max() > alert["pitch"].max() + 10  # nods


def test_labels_cover_alert_then_drowsy():
    s = drowsy_session()
    assert s.labels[["start_ms", "end_ms", "label"]].values.tolist() == [
        [0, 60_000, 0],
        [60_000, 180_000, 1],
    ]


def test_dropouts_follow_the_gap_policy():
    s = drowsy_session(lighting="night")
    stream = s.stream
    assert (~stream["face_detected"]).any()
    assert (stream["held"] == ~stream["face_detected"] & stream["ear"].notna()).all()
    assert stream.loc[stream["face_detected"], "ear"].notna().all()


def test_same_seed_same_data():
    pd.testing.assert_frame_equal(drowsy_session(3).stream, drowsy_session(3).stream)


def test_dataset_layout_and_calibration_passes():
    sessions = generate_dataset(4, seed=1, duration_s=120)
    assert [(s.subject_id, s.session_id) for s in sessions[:2]] == [
        ("syn000", "alert"),
        ("syn000", "drowsy"),
    ]
    assert {s.conditions["lighting"] for s in sessions} == {"day", "night"}
    baselines = set()
    for s in sessions:
        result = calibrate_stream(
            s.stream,
            duration_s=30,
            min_valid_fraction=0.8,
            max_ear_rel_iqr=0.2,
            min_ear_baseline=0.15,
        )
        assert result.is_acceptable, (s.subject_id, s.session_id, result)
        baselines.add(round(result.ear_baseline, 2))
    assert len(baselines) > 1  # subjects differ


def test_too_short_sessions_raise():
    with pytest.raises(ValueError, match="twice"):
        generate_dataset(2, seed=0, duration_s=50)


def test_write_dataset(tmp_path):
    sessions = generate_dataset(2, seed=2, duration_s=90)
    write_dataset(sessions, tmp_path / "processed" / "syn", tmp_path / "raw")

    table = pd.read_parquet(tmp_path / "processed/syn/syn001/drowsy.features.parquet")
    assert set(table.columns) == PHASE2_COLUMNS
    meta = json.loads(
        (tmp_path / "processed/syn/syn001/drowsy.meta.json").read_text(encoding="utf-8")
    )
    assert meta == {"fps": 10.0, "decoded_frames": 900, "synthetic": True}
    assert len(load_label_intervals(tmp_path / "raw/labels.csv")) == 6  # 2 + 2x2
    assert load_sessions(tmp_path / "raw/sessions.csv")["lighting"].tolist() == [
        "day",
        "day",
        "night",
        "night",
    ]
