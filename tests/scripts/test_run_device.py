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
from drowsiness.models.base import MODEL_FEATURES
from drowsiness.models.baselines import MajorityClassBaseline

MODEL_PATH = resolve_path(require(load_config(), "landmarks.model_path"))
pytestmark = pytest.mark.skipif(
    not MODEL_PATH.is_file(), reason="run scripts/download_models.py"
)


def load_script():
    path = PROJECT_ROOT / "scripts" / "run_device.py"
    spec = importlib.util.spec_from_file_location("run_device", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeCamera:
    def __init__(self, frames):
        self.frames, self.i, self.released = frames, 0, False

    def read(self):
        if self.i >= len(self.frames):
            return False, None
        self.i += 1
        return True, self.frames[self.i - 1]

    def release(self):
        self.released = True


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.05  # probe_fps reads it once per frame -> 20 fps camera
        return self.t


@pytest.fixture
def setup(tmp_path, monkeypatch):
    config = load_config()
    config["paths"].update(
        reports_dir=str(tmp_path / "reports"), models_dir=str(tmp_path / "models")
    )
    config["landmarks"]["model_path"] = str(MODEL_PATH)
    config["calibration"]["duration_s"] = 1
    config["windowing"].update(window_s=2, step_s=1)
    config["recording"].update(probe_frames=5, max_calibration_attempts=2)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    # A trained "model": majority class at a 20% drowsy rate (always alert).
    (tmp_path / "reports" / "demo").mkdir(parents=True)
    (tmp_path / "models" / "demo").mkdir(parents=True)
    X = pd.DataFrame(np.zeros((5, len(MODEL_FEATURES))), columns=MODEL_FEATURES)
    joblib.dump(
        MajorityClassBaseline().fit(X, np.array([1, 0, 0, 0, 0])),
        tmp_path / "models" / "demo" / "majority_class.joblib",
    )
    pd.DataFrame({"rung": [0], "model": ["majority_class"], "roc_auc": [0.5]}).to_csv(
        tmp_path / "reports" / "demo" / "baseline_comparison.csv", index=False
    )

    script = load_script()
    monkeypatch.setattr(script, "clock", FakeClock())
    portrait = cv2.imread(
        str(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    )
    small = cv2.resize(portrait, (256, 300))
    args = [
        "--dataset",
        "demo",
        "--config",
        str(config_path),
        "--no-preview",
        "--no-sound",
    ]

    def use_camera(frames):
        camera = FakeCamera(frames)
        monkeypatch.setattr(script, "open_camera", lambda index: camera)
        return camera

    return dict(script=script, args=args, face=small, use_camera=use_camera)


def test_runs_live_and_writes_logs(setup):
    camera = setup["use_camera"]([setup["face"]] * 85)  # 5 probe + 80 processed

    log_dir = setup["script"].main(setup["args"])

    assert camera.released
    summary = json.loads((log_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["model"] == "majority_class"
    assert summary["frames"] == 80
    assert (
        len(summary["calibrations"]) == 1
        and summary["calibrations"][0]["is_acceptable"]
    )
    # 20 fps: calibration 1 s = 20 frames, then 60 running frames; a 2 s window
    # (40 frames) every 1 s (20 frames) is scored at running frames 40 and 60.
    assert summary["windows_scored"] == 2
    assert summary["level_share"]["NONE"] == 1.0
    assert set(summary["latency"]) == {
        "capture", "landmarks", "features", "classify", "alert", "total",
    }  # fmt: skip
    frames = pd.read_csv(log_dir / "frames.csv")
    assert (
        frames["phase"].iloc[0] == "calibrating"
        and frames["phase"].iloc[-1] == "running"
    )


def test_stops_after_repeated_calibration_failures(setup):
    black = np.zeros_like(setup["face"])
    setup["use_camera"]([black] * 100)
    log_dir = setup["script"].main(setup["args"])
    summary = json.loads((log_dir / "summary.json").read_text(encoding="utf-8"))
    assert [c["is_acceptable"] for c in summary["calibrations"]] == [False, False]
    assert summary["windows_scored"] == 0


def test_status_lines():
    from drowsiness.deploy.alert import AlertLevel
    from drowsiness.deploy.pipeline import FrameResult

    script = load_script()
    running = FrameResult(5, 500, "running", True, ear_norm=0.9, closure_s=0.0)
    running.level = AlertLevel.WARNING
    lines = script.status_lines(running, 0.42, 25)
    assert lines[0] == "WARNING   drowsiness score 0.42"
    assert "eye openness 0.90" in lines[1]
    calibrating = FrameResult(1, 100, "calibrating", False)
    assert "CALIBRATING" in script.status_lines(calibrating, None, 25)[0]
