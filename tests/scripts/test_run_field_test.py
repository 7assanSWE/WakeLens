import importlib.util
import json

import cv2
import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from matplotlib import cbook

from drowsiness.config import PROJECT_ROOT, load_config, require, resolve_path
from drowsiness.datasets.split import load_or_create_split
from drowsiness.models.base import MODEL_FEATURES
from drowsiness.models.baselines import MajorityClassBaseline

MODEL_PATH = resolve_path(require(load_config(), "landmarks.model_path"))
pytestmark = pytest.mark.skipif(
    not MODEL_PATH.is_file(), reason="run scripts/download_models.py"
)
FPS_STEP = 0.05  # fake clock step: probe_fps measures 20 fps


def load_script():
    path = PROJECT_ROOT / "scripts" / "run_field_test.py"
    spec = importlib.util.spec_from_file_location("run_field_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeCamera:
    def __init__(self, frames):
        self.frames, self.i = frames, 0

    def read(self):
        if self.i >= len(self.frames):
            return False, None
        self.i += 1
        return True, self.frames[self.i - 1]

    def release(self):
        pass


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += FPS_STEP
        return self.t


@pytest.fixture
def setup(tmp_path, monkeypatch):
    protocol = tmp_path / "tiny.yaml"
    protocol.write_text(
        "name: tiny\nsegments:\n"
        "  - {name: calibration, label: 0, duration_s: 1, prompt: look ahead}\n"
        "  - {name: drowsy, label: 1, duration_s: 1, prompt: close your eyes}\n"
        "  - {name: recovery, label: 0, duration_s: 1, prompt: wake up}\n",
        encoding="utf-8",
    )
    config = load_config()
    config["paths"].update(
        reports_dir=str(tmp_path / "reports"),
        models_dir=str(tmp_path / "models"),
        splits_dir=str(tmp_path / "splits"),
    )
    config["landmarks"]["model_path"] = str(MODEL_PATH)
    config["calibration"]["duration_s"] = 1
    config["deploy"]["switch"]["enabled"] = False  # one model is enough here
    config["windowing"].update(window_s=1, step_s=0.5)
    config["recording"].update(
        probe_frames=5, max_calibration_attempts=3, protocol=str(protocol)
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    (tmp_path / "reports" / "demo").mkdir(parents=True)
    (tmp_path / "models" / "demo").mkdir(parents=True)
    X = pd.DataFrame(np.zeros((4, len(MODEL_FEATURES))), columns=MODEL_FEATURES)
    joblib.dump(
        MajorityClassBaseline().fit(X, np.array([1, 0, 0, 0])),
        tmp_path / "models" / "demo" / "majority_class.joblib",
    )
    pd.DataFrame({"rung": [0], "model": ["majority_class"], "roc_auc": [0.5]}).to_csv(
        tmp_path / "reports" / "demo" / "baseline_comparison.csv", index=False
    )
    load_or_create_split(
        tmp_path / "splits" / "demo_split.json",
        ["used1", "used2", "used3"],
        ratios={"train": 0.7, "val": 0.15, "test": 0.15},
        seed=0,
        dataset="demo",
    )

    script = load_script()
    monkeypatch.setattr(script, "clock", FakeClock())
    portrait = cv2.imread(
        str(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    )
    face = cv2.resize(portrait, (256, 300))

    def use_camera(frames):
        monkeypatch.setattr(script, "open_camera", lambda index: FakeCamera(frames))

    args = [
        "--dataset", "demo", "--config", str(config_path),
        "--condition", "lighting=day",
        "--no-preview", "--no-sound", "--model-source", "trained",
    ]  # fmt: skip
    return dict(script=script, args=args, face=face, use_camera=use_camera)


def test_fresh_subject_protocol_run(setup):
    setup["use_camera"]([setup["face"]] * 200)
    log_dir = setup["script"].main([*setup["args"], "--subject", "NEW01"])

    summary = json.loads((log_dir / "summary.json").read_text(encoding="utf-8"))
    frames = pd.read_csv(log_dir / "frames.csv")
    # 20 fps: protocol is 3 s = 60 frames: calibration, drowsy, recovery.
    assert summary["stop_reason"] == "finished"
    assert summary["tag"] == "fresh_subject" and summary["subject_id"] == "NEW01"
    assert summary["fps"] == pytest.approx(20) and summary["window_s"] == 1
    assert len(frames) == 60
    assert (
        frames["segment"].tolist()
        == ["calibration"] * 20 + ["drowsy"] * 20 + ["recovery"] * 20
    )
    assert frames["truth_label"].tolist() == [0] * 20 + [1] * 20 + [0] * 20
    assert frames["score"].notna().sum() == 3  # 1 s windows every 0.5 s over 2 s


def test_subject_from_a_split_is_refused(setup):
    setup["use_camera"]([setup["face"]] * 10)
    with pytest.raises(ValueError, match="not a fresh subject"):
        setup["script"].main([*setup["args"], "--subject", "used1"])


def test_calibration_retry_restarts_the_protocol(setup):
    black = np.zeros_like(setup["face"])
    # 5 probe frames, 20 frames without a face (calibration rejected), then faces.
    setup["use_camera"]([setup["face"]] * 5 + [black] * 20 + [setup["face"]] * 100)
    log_dir = setup["script"].main([*setup["args"], "--subject", "NEW02"])

    summary = json.loads((log_dir / "summary.json").read_text(encoding="utf-8"))
    frames = pd.read_csv(log_dir / "frames.csv")
    assert [c["is_acceptable"] for c in summary["calibrations"]] == [False, True]
    # Rows 0-19: the rejected attempt; the protocol restarts at row 20.
    assert frames["segment"].iloc[20:40].eq("calibration").all()
    assert frames["segment"].iloc[40:60].eq("drowsy").all()
    assert len(frames) == 80


def test_timeline_prompts_follow_segments(setup):
    from drowsiness.collection.protocol import Protocol, Segment, schedule

    protocol = Protocol(
        "p", (Segment("calibration", 0, 1, "look"), Segment("x", 1, 1, "blink"))
    )
    timeline = setup["script"].ProtocolTimeline(schedule(protocol, 10))
    assert timeline.prompt(3) == "look" and timeline.prompt(12) == "blink"
    assert timeline.finished(20) and not timeline.finished(19)
    timeline.annotate(4)
    timeline.restart()
    assert timeline.prompt(5) == "look" and timeline.finished(25)
