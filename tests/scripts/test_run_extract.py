import importlib.util
import json

import cv2
import numpy as np
import pytest
import yaml
from matplotlib import cbook

from drowsiness.config import PROJECT_ROOT, load_config, require, resolve_path
from drowsiness.landmarks.table import read_landmark_table

MODEL_PATH = resolve_path(require(load_config(), "landmarks.model_path"))
pytestmark = pytest.mark.skipif(
    not MODEL_PATH.is_file(), reason="run scripts/download_models.py"
)


def load_script():
    path = PROJECT_ROOT / "scripts" / "run_extract.py"
    spec = importlib.util.spec_from_file_location("run_extract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config_path(tmp_path):
    config = load_config()
    config["paths"]["processed_dir"] = str(tmp_path / "processed")
    config["landmarks"]["model_path"] = str(MODEL_PATH)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


@pytest.fixture
def video(tmp_path):
    portrait = cv2.imread(
        str(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    )
    frames = [np.zeros_like(portrait)] * 2 + [portrait] * 6
    height, width = portrait.shape[:2]
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (width, height)
    )
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


def test_writes_table_and_meta(tmp_path, config_path, video):
    run_extract = load_script()
    args = [
        str(video),
        "--dataset",
        "demo",
        "--subject",
        "s01",
        "--config",
        str(config_path),
    ]

    out = run_extract.main(args)

    assert out == tmp_path / "processed" / "demo" / "s01" / "clip.parquet"
    table = read_landmark_table(out)
    assert list(table["frame_index"]) == [2, 3, 4, 5, 6, 7]
    meta = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["subject"] == "s01" and meta["session"] == "clip"
    assert meta["decoded_frames"] == 8
    assert meta["detected_frames"] == 6
    assert meta["failure_rate"] == pytest.approx(0.25)


def test_refuses_to_overwrite_without_flag(config_path, video):
    run_extract = load_script()
    args = [
        str(video),
        "--dataset",
        "demo",
        "--subject",
        "s01",
        "--config",
        str(config_path),
    ]
    run_extract.main(args)
    with pytest.raises(FileExistsError, match="--overwrite"):
        run_extract.main(args)
    run_extract.main([*args, "--overwrite"])
