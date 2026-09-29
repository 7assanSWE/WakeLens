import importlib.util
import json

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from matplotlib import cbook

from drowsiness.config import PROJECT_ROOT, load_config, require, resolve_path
from drowsiness.landmarks.table import frames_to_table, write_landmark_table

MODEL_PATH = resolve_path(require(load_config(), "landmarks.model_path"))


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(
        name, PROJECT_ROOT / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config_path(tmp_path):
    config = load_config()
    config["paths"]["processed_dir"] = str(tmp_path / "processed")
    config["landmarks"]["model_path"] = str(MODEL_PATH)
    config["features"]["max_gap_frames"] = 3
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_missing_landmark_meta_raises(tmp_path, config_path):
    table_path = write_landmark_table(frames_to_table([]), tmp_path / "s.parquet")
    with pytest.raises(FileNotFoundError, match="run_extract"):
        load_script("run_features").main(
            [str(table_path), "--config", str(config_path)]
        )


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="run scripts/download_models.py")
def test_extract_then_features(tmp_path, config_path):
    portrait = cv2.imread(
        str(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    )
    black = np.zeros_like(portrait)
    # face, 2-frame dropout (held), face, 5-frame dropout (too long), face
    frames = (
        [portrait] * 4 + [black] * 2 + [portrait] * 3 + [black] * 5 + [portrait] * 2
    )
    video = tmp_path / "clip.avi"
    h, w = portrait.shape[:2]
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (w, h))
    for frame in frames:
        writer.write(frame)
    writer.release()

    landmarks = load_script("run_extract").main(
        [
            str(video),
            "--dataset",
            "demo",
            "--subject",
            "s01",
            "--config",
            str(config_path),
        ]
    )
    out = load_script("run_features").main(
        [str(landmarks), "--config", str(config_path)]
    )

    assert out == landmarks.with_suffix(".features.parquet")
    features = pd.read_parquet(out)
    assert len(features) == 16
    assert features["held"].tolist() == [False] * 4 + [True] * 2 + [False] * 10
    states = features["eye_state"].tolist()
    assert states[:9] == ["open"] * 9  # dropout frames 4-5 held as open
    assert states[9:14] == ["no_face"] * 5
    assert states[14:] == ["open"] * 2

    meta = json.loads(
        out.with_name("clip.features.meta.json").read_text(encoding="utf-8")
    )
    assert meta["frames"] == 16
    assert meta["gap_count"] == 2
    assert meta["longest_gap_frames"] == 5
    assert meta["held_frames"] == 2
    assert meta["low_confidence"] is True

    with pytest.raises(FileExistsError):
        load_script("run_features").main([str(landmarks), "--config", str(config_path)])
