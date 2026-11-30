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
    config["calibration"].update(duration_s=1, live_duration_s=1)
    config["windowing"].update(window_s=2, step_s=1)
    config["recording"].update(probe_frames=5, max_calibration_attempts=2)
    # The day/night switch runs the demo model for both routes.
    config["deploy"]["switch"]["night_dataset"] = "demo"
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
        "--model-source",
        "trained",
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
    assert summary["model"] == "majority_class | night: majority_class"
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
    # Every frame's brightness is logged; each scored window names its route,
    # set by the (constant) image brightness against the configured cut.
    assert frames["brightness"].between(1, 254).all()
    cut = require(load_config(), "deploy.switch.brightness_cut")
    expected = "night" if frames["brightness"].iloc[0] < cut else "day"
    assert frames.loc[frames["score"].notna(), "route"].tolist() == [expected] * 2


def test_stops_after_repeated_calibration_failures(setup):
    black = np.zeros_like(setup["face"])
    setup["use_camera"]([black] * 100)
    log_dir = setup["script"].main(setup["args"])
    summary = json.loads((log_dir / "summary.json").read_text(encoding="utf-8"))
    assert [c["is_acceptable"] for c in summary["calibrations"]] == [False, False]
    assert summary["windows_scored"] == 0


def test_replay_run_is_tagged(setup, tmp_path):
    frames = tmp_path / "replay"
    frames.mkdir()
    names = []
    for i in range(60):
        cv2.imwrite(str(frames / f"{i}.jpg"), setup["face"])
        names.append(f"{i}.jpg")
    frame_list = tmp_path / "session.txt"
    frame_list.write_text("\n".join(names), encoding="utf-8")

    log_dir = setup["script"].main(
        [
            *setup["args"],
            "--replay", str(frame_list),
            "--frames-dir", str(frames),
            "--replay-fps", "20",
            "--tag", "soak",
            "--condition", "lighting=day",
        ]
    )  # fmt: skip

    summary = json.loads((log_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["source"] == "replay:session"
    assert summary["tag"] == "soak"
    assert (summary["fps"], summary["window_s"]) == (20.0, 2)
    assert summary["conditions"] == {"lighting": "day"}
    assert summary["frames"] == 60  # no fps probe consumes replay frames
    assert summary["stop_reason"] == "camera returned no frame"
