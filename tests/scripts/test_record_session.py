import importlib.util
import json

import cv2
import pytest
import yaml
from matplotlib import cbook

from drowsiness.collection.labeling import parse_conditions
from drowsiness.config import PROJECT_ROOT, load_config, require, resolve_path

MODEL_PATH = resolve_path(require(load_config(), "landmarks.model_path"))


def load_script():
    path = PROJECT_ROOT / "scripts" / "record_session.py"
    spec = importlib.util.spec_from_file_location("record_session", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeCamera:
    def __init__(self, frame, n):
        self.frame, self.left, self.released = frame, n, False

    def read(self):
        if self.left == 0:
            return False, None
        self.left -= 1
        return True, self.frame

    def release(self):
        self.released = True


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.1  # 10 fps camera
        return self.t


@pytest.fixture
def setup(tmp_path, monkeypatch):
    protocol = tmp_path / "tiny.yaml"
    protocol.write_text(
        "name: tiny\nsegments:\n"
        "  - {name: calibration, label: 0, duration_s: 1, prompt: look ahead}\n"
        "  - {name: drowsy, label: 1, duration_s: 0.5, prompt: slow blinks}\n"
        "  - {name: recovery, label: 0, duration_s: 0.5, prompt: wake up}\n",
        encoding="utf-8",
    )
    config = load_config()
    config["paths"]["raw_dir"] = str(tmp_path / "raw")
    config["landmarks"]["model_path"] = str(MODEL_PATH)
    config["calibration"]["duration_s"] = 1
    config["recording"].update(probe_frames=10, protocol=str(protocol))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    script = load_script()
    portrait = cv2.imread(
        str(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    )
    camera = FakeCamera(portrait, n=40)
    monkeypatch.setattr(script, "open_camera", lambda index: camera)
    monkeypatch.setattr(script, "clock", FakeClock())
    base = ["--subject", "S01", "--session", "day_1", "--config", str(config_path)]
    return dict(script=script, camera=camera, base=base, raw=tmp_path / "raw")


def test_parse_conditions():
    assert parse_conditions(["lighting=day", "glasses=no"]) == {
        "lighting": "day",
        "glasses": "no",
    }
    for bad in (["lighting"], ["=day"], ["a=1", "a=2"]):
        with pytest.raises(ValueError):
            parse_conditions(bad)


def test_kss_must_be_1_to_9():
    script = load_script()
    assert script.ask_kss("before", 5) == 5
    with pytest.raises(ValueError, match="1-9"):
        script.ask_kss("before", 10)


def test_lighting_condition_is_required(setup):
    with pytest.raises(ValueError, match="lighting"):
        setup["script"].main([*setup["base"], "--kss-start", "3", "--no-preview"])


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="run scripts/download_models.py")
def test_records_a_session_end_to_end(setup):
    args = [
        *setup["base"],
        "--condition", "lighting=day",
        "--condition", "glasses=no",
        "--kss-start", "3",
        "--kss-end", "4",
        "--notes", "dry run",
        "--no-preview",
    ]  # fmt: skip
    meta = setup["script"].main(args)

    folder = setup["raw"] / "own" / "S01"
    assert (folder / "day_1.avi").is_file()
    assert (folder / "day_1.frames.csv").is_file()
    saved = json.loads((folder / "day_1.session.json").read_text(encoding="utf-8"))
    assert saved == meta
    assert meta["conditions"] == {"lighting": "day", "glasses": "no"}
    assert (meta["kss_start"], meta["kss_end"]) == (3, 4)
    assert meta["fps"] == pytest.approx(10.0)
    assert meta["frames"] == 20
    assert meta["calibration"]["is_acceptable"]
    assert meta["protocol"] == "tiny"
    assert setup["camera"].released

    with pytest.raises(FileExistsError):
        setup["script"].main(args)
