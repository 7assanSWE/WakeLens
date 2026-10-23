import importlib.util
import json

import cv2
import numpy as np
import pytest
import yaml

from drowsiness.config import PROJECT_ROOT, load_config


def load_script():
    path = PROJECT_ROOT / "scripts" / "fit_switch_cut.py"
    spec = importlib.util.spec_from_file_location("fit_switch_cut", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(root, subject, session, gray, lighting, fps=10, seconds=40):
    folder = root / subject
    folder.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(folder / f"{session}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), fps, (32, 24)
    )
    for _ in range(fps * seconds):
        writer.write(np.full((24, 32, 3), gray, np.uint8))
    writer.release()
    (folder / f"{session}.session.json").write_text(
        json.dumps({"conditions": {"lighting": lighting}, "fps": fps})
    )


@pytest.fixture
def args(tmp_path):
    config = load_config()
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return ["--config", str(path), "--dir", str(tmp_path / "own"), "--step", "5"]


def test_cut_is_halfway_between_night_and_day_windows(tmp_path, args, capsys):
    record(tmp_path / "own", "S01", "day_1", 150, "day")
    record(tmp_path / "own", "S01", "night_1", 50, "night")
    record(tmp_path / "own", "S01", "dusk", 100, "dusk")  # untagged: skipped

    cut = load_script().main(args)

    assert cut == pytest.approx(100.0, abs=2.0)  # MJPG shifts gray levels slightly
    assert "deploy.switch.brightness_cut:" in capsys.readouterr().out


def test_overlapping_day_and_night_images_cannot_be_split(tmp_path, args):
    record(tmp_path / "own", "S01", "day_1", 60, "day")
    record(tmp_path / "own", "S01", "night_1", 80, "night")
    with pytest.raises(ValueError, match="overlap"):
        load_script().main(args)
