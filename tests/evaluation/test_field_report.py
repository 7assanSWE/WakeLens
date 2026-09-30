import json
from datetime import datetime

import numpy as np
import pandas as pd

from drowsiness.evaluation.field_report import is_replay, load_runs, render_markdown

TARGETS = {"day": 0.75, "night": 0.70}
NOW = datetime(2026, 10, 1, 12, 0)


def write_run(root, name, summary, frames=None):
    run = root / name
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    if frames is not None:
        frames.to_csv(run / "frames.csv", index=False)
    return run


def labeled_frames():
    """10 fps: 10 calibration, 20 alert, 20 drowsy frames; 1 s windows."""
    n = 50
    score = [np.nan] * n
    for i, s in ((19, 0.2), (29, 0.1), (39, 0.8), (49, 0.9)):
        score[i] = s
    return pd.DataFrame(
        {
            "t_ms": np.arange(n) * 100,
            "phase": ["calibrating"] * 10 + ["running"] * 40,
            "segment": ["calibration"] * 10 + ["alert"] * 20 + ["drowsy"] * 20,
            "truth_label": [0] * 30 + [1] * 20,
            "score": score,
            "level": ["NONE"] * 42 + ["WARNING"] * 8,
        }
    )


def base_summary(**extra):
    summary = {
        "frames": 50,
        "duration_s": 5.0,
        "sustained_fps": 10.0,
        "latency": {"total": {"mean_ms": 9.0, "p95_ms": 12.0}},
        "calibrations": [{"is_acceptable": True}],
        "alert_events": [],
        "stop_reason": "finished",
        "fps": 10.0,
        "window_s": 1,
    }
    summary.update(extra)
    return summary


def test_is_replay():
    assert is_replay({"source": "replay:x"})
    assert not is_replay({"source": "camera:0"})


def test_no_runs_says_nothing_was_run(tmp_path):
    md = render_markdown(
        load_runs(tmp_path / "device", 0.5, 0.5),
        targets=TARGETS,
        target_metric="accuracy",
        offline={"day": 0.879},
        generated=NOW,
    )
    assert "NOT RUN YET" in md
    assert "No fresh-subject field test has been run" in md
    assert "No run with ground truth" in md


def test_fresh_subject_run_is_scored_against_target_and_offline(tmp_path):
    write_run(
        tmp_path / "device",
        "20261001-100000",
        base_summary(
            tag="fresh_subject",
            source="camera:0",
            subject_id="S07",
            conditions={"lighting": "day"},
        ),
        labeled_frames(),
    )
    runs = load_runs(tmp_path / "device", 0.5, 0.5)
    assert runs[0]["window_metrics"]["accuracy"] == 1.0
    assert runs[0]["alert_timing"]["detected_segments"] == 1

    md = render_markdown(
        runs,
        targets=TARGETS,
        target_metric="accuracy",
        offline={"day": 0.879},
        generated=NOW,
    )
    assert (
        "| Fresh subject through the scripted protocol | tag `fresh_subject` "
        "| 1 | done |" in md
    )
    assert (
        "| 20261001-100000 | yes | day | 4 | 1.000 | 0.750 | yes | 0.879 | 0.121 |"
        in md
    )
    assert "is 0.121 above the offline test value 0.879; target 0.750 met" in md


def test_replays_never_count_as_field_tests(tmp_path):
    write_run(
        tmp_path / "device",
        "20261001-110000",
        base_summary(
            tag="fresh_subject",
            source="replay:001",
            duration_s=4000.0,
            conditions={"lighting": "day"},
        ),
        labeled_frames(),
    )
    md = render_markdown(
        load_runs(tmp_path / "device", 0.5, 0.5),
        targets=TARGETS,
        target_metric="accuracy",
        offline={},
        generated=NOW,
    )
    assert "(0 on a live camera, 1 replayed)" in md
    assert (
        "| Phase 11 device run | >= 10 min on a live camera, clean stop "
        "| 0 | NOT RUN YET |" in md
    )
    assert "| replay | day |" in md
    assert "No fresh-subject field test has been run" in md


def test_long_run_needs_two_hours(tmp_path):
    write_run(
        tmp_path / "device",
        "a",
        base_summary(tag="long_run", source="camera:0", duration_s=3600.0),
    )
    write_run(
        tmp_path / "device",
        "b",
        base_summary(
            tag="long_run",
            source="camera:0",
            duration_s=7300.0,
            stop_reason="duration reached",
        ),
    )
    md = render_markdown(
        load_runs(tmp_path / "device", 0.5, 0.5),
        targets=TARGETS,
        target_metric="accuracy",
        offline={},
        generated=NOW,
    )
    assert "| Multi-hour continuous run | tag `long_run`, >= 2 h | 1 | done |" in md
    assert (
        # both runs last >= 10 min with a clean stop
        "| Phase 11 device run | >= 10 min on a live camera, clean stop | 2 | done |"
        in md
    )


def test_abnormal_end_is_reported(tmp_path):
    write_run(tmp_path / "device", "c", base_summary(source="camera:0", stop_reason=""))
    md = render_markdown(
        load_runs(tmp_path / "device", 0.5, 0.5),
        targets=TARGETS,
        target_metric="accuracy",
        offline={},
        generated=NOW,
    )
    assert "ended abnormally" in md
