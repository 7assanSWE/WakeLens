import importlib.util
import zipfile

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from drowsiness.config import PROJECT_ROOT, load_config
from drowsiness.windowing.labels import (
    load_calibration_map,
    load_label_intervals,
    load_sessions,
)


def load_script():
    path = PROJECT_ROOT / "scripts" / "prepare_drozy.py"
    spec = importlib.util.spec_from_file_location("prepare_drozy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def video_bytes(tmp_path, fps, frames):
    path = tmp_path / f"v{fps}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for _ in range(frames):
        writer.write(np.full((48, 64, 3), 30, dtype=np.uint8))
    writer.release()
    return path.read_bytes()


@pytest.fixture
def archive(tmp_path):
    """Subject 1: tests 1 (30 fps) and 2 (15 fps, dark); subject 2: test 2 only."""
    zip_path = tmp_path / "DROZY.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("DROZY/KSS.txt", "3 7 0\n0 4 0\n")
        zf.writestr("DROZY/README.md", "readme")
        zf.writestr("DROZY/videos_i8/1-1.mp4", video_bytes(tmp_path, 30, 60))
        zf.writestr("DROZY/videos_i8/1-2.mp4", video_bytes(tmp_path, 15, 30))
        zf.writestr("DROZY/videos_i8/2-2.mp4", video_bytes(tmp_path, 15, 30))
    config = load_config()
    root = tmp_path / "drozy"
    config["datasets"]["drozy"].update(
        archive=str(zip_path),
        root=str(root),
        videos_dir=str(root / "videos"),
        labels_path=str(root / "labels.csv"),
        sessions_path=str(root / "sessions.csv"),
        calibration_path=str(root / "calibration.csv"),
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return dict(root=root, args=["--config", str(config_path)])


def test_prepare_writes_index_in_pipeline_formats(archive):
    root = load_script().main(archive["args"])

    manifest = pd.read_csv(root / "sequences.csv", dtype={"subject_id": str})
    assert manifest[["subject_id", "session_id", "fps", "frames"]].values.tolist() == [
        ["01", "test1", 30.0, 60],
        ["01", "test2", 15.0, 30],
        ["02", "test2", 15.0, 30],
    ]
    assert (root / "videos" / "01-2.mp4").is_file()
    assert (root / "KSS.txt").is_file()

    labels = load_label_intervals(root / "labels.csv")
    assert labels[["session_id", "start_ms", "end_ms", "label"]].values.tolist() == [
        ["test1", 0, 2000, 0],
        ["test2", 0, 2000, 1],  # KSS 7, 30 frames at 15 fps
        ["test2", 0, 2000, 0],  # KSS 4
    ]
    sessions = load_sessions(root / "sessions.csv")
    assert sessions["lighting"].tolist() == ["day", "night", "night"]
    assert load_calibration_map(root / "calibration.csv") == {
        ("01", "test1"): "test1",
        ("01", "test2"): "test1",
    }


def test_prepare_refuses_to_overwrite(archive):
    script = load_script()
    script.main(archive["args"])
    with pytest.raises(FileExistsError):
        script.main(archive["args"])
    script.main([*archive["args"], "--overwrite"])


def test_missing_archive_points_to_download(tmp_path, archive):
    config = yaml.safe_load(open(archive["args"][1]))
    config["datasets"]["drozy"]["archive"] = str(tmp_path / "nope.zip")
    path = tmp_path / "c2.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(FileNotFoundError, match="orbi.uliege.be"):
        load_script().main(["--config", str(path)])
