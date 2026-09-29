import importlib.util
import json

import pandas as pd
import pytest
import yaml

from drowsiness.config import PROJECT_ROOT, load_config
from drowsiness.windowing.labels import load_label_intervals, load_sessions


def load_script():
    path = PROJECT_ROOT / "scripts" / "label_session.py"
    spec = importlib.util.spec_from_file_location("label_session", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def session_meta(**overrides):
    meta = {
        "dataset": "own",
        "subject_id": "S01",
        "session_id": "day_1",
        "conditions": {"lighting": "day", "glasses": "no"},
        "video": "day_1.avi",
        "fps": 10.0,
        "frames": 20,
        "stopped_early": False,
        "calibration": {"is_acceptable": True, "rejection_reasons": []},
        "segments": [
            {"name": "calibration", "label": 0, "start_frame": 0, "stop_frame": 10},
            {"name": "drowsy", "label": 1, "start_frame": 10, "stop_frame": 15},
            {"name": "recovery", "label": 0, "start_frame": 15, "stop_frame": 20},
        ],
    }
    meta.update(overrides)
    return meta


@pytest.fixture
def setup(tmp_path):
    config = load_config()
    config["datasets"]["own"] = {
        "labels_path": str(tmp_path / "own/labels.csv"),
        "sessions_path": str(tmp_path / "own/sessions.csv"),
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    def write_meta(**overrides):
        path = tmp_path / "own" / "S01" / "day_1.session.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(session_meta(**overrides)), encoding="utf-8")
        return path

    return dict(tmp=tmp_path, config=str(config_path), write_meta=write_meta)


def test_from_protocol_writes_labels_and_sessions(setup):
    meta_path = setup["write_meta"]()
    out = load_script().main(
        ["from-protocol", str(meta_path), "--config", setup["config"]]
    )

    labels = load_label_intervals(out)
    assert labels[["start_ms", "end_ms", "label"]].values.tolist() == [
        [0, 1000, 0],
        [1000, 1500, 1],
        [1500, 2000, 0],
    ]
    sessions = load_sessions(setup["tmp"] / "own/sessions.csv")
    assert sessions.to_dict("records") == [
        {"subject_id": "S01", "session_id": "day_1", "lighting": "day", "glasses": "no"}
    ]


def test_relabeling_replaces_instead_of_duplicating(setup):
    meta_path = setup["write_meta"]()
    args = ["from-protocol", str(meta_path), "--config", setup["config"]]
    load_script().main(args)
    out = load_script().main(args)
    assert len(pd.read_csv(out)) == 3
    assert len(pd.read_csv(setup["tmp"] / "own/sessions.csv")) == 1


def test_manual_mode_uses_reviewed_intervals(setup, monkeypatch):
    meta_path = setup["write_meta"]()
    script = load_script()
    seen = {}

    def fake_review(video, n_frames, fps):
        seen.update(video=video, n_frames=n_frames, fps=fps)
        return [(1200, 1500, 1)]

    monkeypatch.setattr(script, "review", fake_review)
    out = script.main(["manual", str(meta_path), "--config", setup["config"]])

    assert seen == {
        "video": meta_path.with_name("day_1.avi"),
        "n_frames": 20,
        "fps": 10.0,
    }
    assert load_label_intervals(out)[
        ["start_ms", "end_ms", "label"]
    ].values.tolist() == [[1200, 1500, 1]]


def test_manual_quit_writes_nothing(setup, monkeypatch):
    meta_path = setup["write_meta"]()
    script = load_script()
    monkeypatch.setattr(script, "review", lambda *a: None)
    assert script.main(["manual", str(meta_path), "--config", setup["config"]]) is None
    assert not (setup["tmp"] / "own/labels.csv").exists()


def test_rejected_calibration_is_warned_about(setup, caplog):
    meta_path = setup["write_meta"](
        calibration={"is_acceptable": False, "rejection_reasons": ["no_valid_frames"]}
    )
    load_script().main(["from-protocol", str(meta_path), "--config", setup["config"]])
    assert any("REJECTED" in r.getMessage() for r in caplog.records)


def test_missing_metadata_raises(setup):
    with pytest.raises(FileNotFoundError):
        load_script().main(
            [
                "from-protocol",
                str(setup["tmp"] / "nope.json"),
                "--config",
                setup["config"],
            ]
        )
