import importlib.util

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from matplotlib import cbook

from drowsiness.config import PROJECT_ROOT, load_config, require, resolve_path

MODEL_PATH = resolve_path(require(load_config(), "landmarks.model_path"))
pytestmark = pytest.mark.skipif(
    not MODEL_PATH.is_file(), reason="run scripts/download_models.py"
)


def load_script(name):
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def indexed(tmp_path):
    """A tiny real-JPEG archive, indexed by prepare_nthu_ddd.py."""
    frames_dir = tmp_path / "archive" / "train"
    (frames_dir / "notdrowsy").mkdir(parents=True)
    (frames_dir / "drowsy" / "yawning").mkdir(parents=True)
    portrait = cv2.imread(
        str(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    )
    small = cv2.resize(portrait, (256, 300))
    for n in range(4):
        name = f"001_glasses_nonsleepyCombination_{n}_notdrowsy.jpg"
        cv2.imwrite(str(frames_dir / "notdrowsy" / name), small)
    for n in range(5):
        image = np.zeros_like(small) if n == 2 else small
        name = f"001_glasses_yawning_{n}_drowsy.jpg"
        cv2.imwrite(str(frames_dir / "drowsy" / "yawning" / name), image)

    config = load_config()
    root = tmp_path / "index"
    config["paths"]["processed_dir"] = str(tmp_path / "processed")
    config["landmarks"]["model_path"] = str(MODEL_PATH)
    config["datasets"]["nthu_ddd"].update(
        frames_dir=str(frames_dir),
        root=str(root),
        labels_path=str(root / "labels.csv"),
        sessions_path=str(root / "sessions.csv"),
        calibration_path=str(root / "calibration.csv"),
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    load_script("prepare_nthu_ddd").main(["--config", str(config_path)])
    return dict(tmp=tmp_path, config=str(config_path))


@pytest.mark.parametrize("workers", ["1", "2"])
def test_processes_every_session(indexed, workers):
    summary_path = load_script("extract_dataset").main(
        ["--config", indexed["config"], "--workers", workers]
    )

    summary = pd.read_csv(summary_path, dtype={"subject_id": str})
    assert summary[["subject_id", "session_id", "frames"]].values.tolist() == [
        ["001", "glasses_nonsleepyCombination", 4],
        ["001", "glasses_yawning", 5],
    ]
    assert summary["failure_rate"].tolist() == pytest.approx([0.0, 0.2])
    session_dir = indexed["tmp"] / "processed" / "nthu_ddd" / "001"
    features = pd.read_parquet(session_dir / "glasses_yawning.features.parquet")
    assert features["face_detected"].tolist() == [True, True, False, True, True]


def test_resumes_by_skipping_finished_sessions(indexed, caplog):
    script = load_script("extract_dataset")
    script.main(["--config", indexed["config"], "--workers", "1"])
    caplog.clear()
    with caplog.at_level("INFO", logger="extract_dataset"):
        script.main(["--config", indexed["config"], "--workers", "1"])
    assert "0 sessions to process (2 already done)" in caplog.text


def test_missing_index_raises(indexed, tmp_path):
    config = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    config["datasets"]["nthu_ddd"]["root"] = str(tmp_path / "nowhere")
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="prepare_nthu_ddd"):
        load_script("extract_dataset").main(["--config", str(path)])
