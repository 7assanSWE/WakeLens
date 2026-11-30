import importlib.util
import re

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
    path = PROJECT_ROOT / "scripts" / "live_monitor.py"
    spec = importlib.util.spec_from_file_location("live_monitor", path)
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
        self.t += 0.1  # probe sees 10 fps; one print per few frames
        return self.t


@pytest.fixture
def run(tmp_path, monkeypatch):
    config = load_config()
    config["paths"].update(
        reports_dir=str(tmp_path / "reports"), models_dir=str(tmp_path / "models")
    )
    config["landmarks"]["model_path"] = str(MODEL_PATH)
    config["calibration"].update(duration_s=1, live_duration_s=1)
    config["deploy"]["switch"]["enabled"] = False  # one model is enough here
    config["windowing"].update(window_s=1, step_s=0.5)
    config["recording"].update(probe_frames=5)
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
    portrait = cv2.imread(
        str(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    )
    face = cv2.resize(portrait, (256, 300))
    script = load_script()
    monkeypatch.setattr(script, "clock", FakeClock())

    def go(frames, *extra):
        monkeypatch.setattr(script, "open_camera", lambda index: FakeCamera(frames))
        return script.main(
            [
                "--dataset", "demo", "--config", str(config_path), "--no-preview",
                "--no-sound", "--model-source", "trained", *extra,
            ]
        )  # fmt: skip

    return dict(go=go, face=face)


def test_prints_every_metric_from_calibration_to_scoring(run, capsys):
    frames = run["go"]([run["face"]] * 45, "--print-every-s", "0.2")  # 5 probe + 40

    lines = [line for line in capsys.readouterr().out.splitlines() if "EAR L" in line]
    assert frames == 40
    assert " calibrating " in lines[0]
    assert "EAR L 0." in lines[0]  # raw EAR shows during calibration
    assert "norm   -  " in lines[0]
    running = [line for line in lines if " running " in line]
    assert running, "no line printed after calibration"
    last = running[-1]
    # same face as calibration -> normalized EAR 1 (landmark tracking, timed by
    # the clock, can move it by 0.01)
    assert re.search(r"norm (0\.99|1\.00|1\.01)", last)
    for label in ("PERCLOS 0.", "closed 0.0s", "MAR 0.", "yaw", "pitch"):
        assert label in last, label
    assert "score 0.25 | NONE" in last  # the majority model's constant score


def test_rejected_calibration_is_retried(run, capsys):
    black = np.zeros_like(run["face"])
    frames = run["go"]([run["face"]] * 5 + [black] * 12 + [run["face"]] * 30)
    out = capsys.readouterr().out
    assert frames == 42
    assert " running " in out  # recovered after the retry
