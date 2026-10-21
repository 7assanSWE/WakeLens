import importlib.util

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from matplotlib import cbook

from drowsiness.config import PROJECT_ROOT, load_config, require, resolve_path

MODEL_PATH = resolve_path(require(load_config(), "landmarks.model_path"))


def load_script(name):
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_video(path, n_frames, fps):
    portrait = cv2.imread(
        str(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    )
    frame = cv2.resize(portrait, (256, 300))
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (256, 300)
    )
    for i in range(n_frames):
        writer.write(np.zeros_like(frame) if i == 2 else frame)
    writer.release()
    return path


def config_for(tmp_path, dataset, **extra):
    config = load_config()
    root = tmp_path / "index"
    config["paths"]["processed_dir"] = str(tmp_path / "processed")
    config["landmarks"]["model_path"] = str(MODEL_PATH)
    config["datasets"][dataset].update(
        videos_dir=str(tmp_path / "videos"),
        root=str(root),
        labels_path=str(root / "labels.csv"),
        sessions_path=str(root / "sessions.csv"),
        calibration_path=str(root / "calibration.csv"),
        **extra,
    )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return str(path), root


def read(root, name):
    return pd.read_csv(root / name, dtype={"subject_id": str, "session_id": str})


@pytest.fixture
def uta(tmp_path):
    videos = tmp_path / "videos"
    write_video(videos / "Fold1_part1" / "01" / "0.avi", 6, 30.0)
    write_video(videos / "Fold1_part1" / "01" / "10.avi", 5, 30.0)
    write_video(videos / "Fold1_part1" / "01" / "5.avi", 4, 30.0)
    write_video(videos / "Fold2_part1" / "13" / "10.avi", 3, 15.0)
    config, root = config_for(
        tmp_path, "uta_rldd", folds_path=str(tmp_path / "index" / "folds.json")
    )
    load_script("prepare_uta_rldd").main(["--config", config])
    return dict(config=config, root=root, tmp=tmp_path)


def test_prepare_uta_rldd_writes_contracts(uta):
    root = uta["root"]
    sequences = read(root, "sequences.csv")
    assert sequences[["subject_id", "session_id", "frames"]].values.tolist() == [
        ["uta-01", "level0", 6],
        ["uta-01", "level5", 4],
        ["uta-01", "level10", 5],
        ["uta-13", "level10", 3],
    ]
    assert sequences["fps"].tolist() == pytest.approx([30, 30, 30, 15])
    labels = read(root, "labels.csv")
    # Low vigilance is not labeled; the 15 fps video spans 3 frames = 200 ms.
    assert labels[["session_id", "end_ms", "label"]].values.tolist() == [
        ["level0", 200, 0],
        ["level10", 167, 1],
        ["level10", 200, 1],
    ]
    sessions = read(root, "sessions.csv")
    assert sessions["vigilance"].tolist() == ["alert", "low", "drowsy", "drowsy"]
    calibration = read(root, "calibration.csv")
    assert set(calibration["calibration_session_id"]) == {"level0"}
    assert "uta-13" not in set(calibration["subject_id"])  # no alert video
    assert (root / "folds.json").is_file() and (root / "manifest.json").is_file()


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="run scripts/download_models.py")
def test_extract_video_dataset_with_pilot_cap(uta):
    load_script("extract_dataset").main(
        [
            "--dataset",
            "uta_rldd",
            "--workers",
            "1",
            "--max-seconds",
            "0.1",
            "--config",
            uta["config"],
        ]
    )
    summary = pd.read_csv(
        uta["tmp"] / "processed" / "uta_rldd" / "extraction_summary.csv"
    )
    # 0.1 s caps 30 fps videos at 3 frames and the 15 fps one at 2.
    frames = summary.set_index(["subject_id", "session_id"])["frames"].to_dict()
    assert frames == {
        ("uta-01", "level0"): 3,
        ("uta-01", "level10"): 3,
        ("uta-01", "level5"): 3,
        ("uta-13", "level10"): 2,
    }
    assert set(summary["fps"]) == {30.0, 15.0}
    features = (
        uta["tmp"] / "processed" / "uta_rldd" / "uta-01" / "level0.features.parquet"
    )
    assert features.is_file()


def test_prepare_nthu_video_and_label_mismatch(tmp_path):
    videos = tmp_path / "videos"
    write_video(videos / "Training" / "001" / "night_glasses" / "yawning.avi", 4, 15.0)
    (
        videos / "Training" / "001" / "night_glasses" / "001_yawning_drowsiness.txt"
    ).write_text("0011")
    write_video(
        videos / "Training" / "001" / "night_glasses" / "nonsleepyCombination.avi",
        3,
        15.0,
    )
    config, root = config_for(tmp_path, "nthu_video")
    load_script("prepare_nthu_video").main(["--config", config])

    labels = read(root, "labels.csv")
    # 15 fps: frame 2 starts at 133 ms (30 fps would wrongly say 67 ms).
    assert labels[["start_ms", "end_ms", "label"]].values.tolist() == [
        [0, 133, 0],
        [133, 267, 1],
    ]
    sessions = read(root, "sessions.csv")
    assert set(sessions["lighting"]) == {"night"}
    assert set(sessions["partition"]) == {"train"}

    (
        videos / "Training" / "001" / "night_glasses" / "001_yawning_drowsiness.txt"
    ).write_text("00111")
    with pytest.raises(ValueError, match="misaligned"):
        load_script("prepare_nthu_video").main(["--config", config, "--overwrite"])
