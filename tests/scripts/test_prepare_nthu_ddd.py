import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import yaml

from drowsiness.config import PROJECT_ROOT, load_config
from drowsiness.windowing.labels import load_label_intervals, load_sessions


def load_script():
    path = PROJECT_ROOT / "scripts" / "prepare_nthu_ddd.py"
    spec = importlib.util.spec_from_file_location("prepare_nthu_ddd", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def archive(tmp_path):
    """Tiny fake archive: subject 001, glasses, alert + yawning recordings."""
    frames = tmp_path / "archive" / "Multi class" / "train"
    (frames / "notdrowsy").mkdir(parents=True)
    (frames / "drowsy" / "yawning").mkdir(parents=True)
    for n in range(3):
        (
            frames / "notdrowsy" / f"001_glasses_nonsleepyCombination_{n}_notdrowsy.jpg"
        ).touch()
    for n, label in enumerate(["notdrowsy", "drowsy", "drowsy", "notdrowsy"]):
        folder = frames / ("notdrowsy" if label == "notdrowsy" else "drowsy/yawning")
        (folder / f"001_glasses_yawning_{n}_{label}.jpg").touch()

    config = load_config()
    root = tmp_path / "index"
    config["datasets"]["nthu_ddd"].update(
        frames_dir=str(frames),
        root=str(root),
        labels_path=str(root / "labels.csv"),
        sessions_path=str(root / "sessions.csv"),
        calibration_path=str(root / "calibration.csv"),
        fps=10,
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return dict(frames=frames, root=root, config=str(config_path))


def test_writes_the_full_index(archive):
    root = load_script().main(["--config", archive["config"]])

    manifest = pd.read_csv(root / "sequences.csv", dtype={"subject_id": str})
    assert manifest[
        ["subject_id", "session_id", "frames", "drowsy_frames"]
    ].values.tolist() == [
        ["001", "glasses_nonsleepyCombination", 3, 0],
        ["001", "glasses_yawning", 4, 2],
    ]
    frame_list = (root / "sequences/001/glasses_yawning.txt").read_text(
        encoding="utf-8"
    )
    assert frame_list.splitlines() == [
        "notdrowsy/001_glasses_yawning_0_notdrowsy.jpg",
        "drowsy/yawning/001_glasses_yawning_1_drowsy.jpg",
        "drowsy/yawning/001_glasses_yawning_2_drowsy.jpg",
        "notdrowsy/001_glasses_yawning_3_notdrowsy.jpg",
    ]

    labels = load_label_intervals(root / "labels.csv")
    yawning = labels[labels["session_id"] == "glasses_yawning"]
    assert yawning[["start_ms", "end_ms", "label"]].values.tolist() == [
        [0, 100, 0],
        [100, 300, 1],
        [300, 400, 0],
    ]
    sessions = load_sessions(root / "sessions.csv")
    assert set(sessions["lighting"]) == {"day"} and set(sessions["glasses"]) == {"yes"}
    calibration = pd.read_csv(root / "calibration.csv", dtype=str)
    assert set(calibration["calibration_session_id"]) == {
        "glasses_nonsleepyCombination"
    }


def test_refuses_to_overwrite_without_flag(archive):
    script = load_script()
    script.main(["--config", archive["config"]])
    with pytest.raises(FileExistsError):
        script.main(["--config", archive["config"]])
    script.main(["--config", archive["config"], "--overwrite"])


def test_missing_frames_dir_raises(archive, tmp_path):
    config = yaml.safe_load(Path(archive["config"]).read_text(encoding="utf-8"))
    config["datasets"]["nthu_ddd"]["frames_dir"] = str(tmp_path / "nope")
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="frames_dir"):
        load_script().main(["--config", str(path)])
