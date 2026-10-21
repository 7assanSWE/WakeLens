import json

import cv2
import numpy as np
import pandas as pd
import pytest
from matplotlib import cbook

from drowsiness.config import load_config, require, resolve_path
from drowsiness.datasets.processing import (
    SequenceJob,
    compute_and_save_features,
    features_path,
    process_sequence,
)
from drowsiness.landmarks.table import frames_to_table, write_landmark_table

MODEL_PATH = resolve_path(require(load_config(), "landmarks.model_path"))


def test_features_path():
    assert (
        features_path(resolve_path("x/s01/day.parquet")).name == "day.features.parquet"
    )


def test_features_need_the_extraction_meta(tmp_path):
    table_path = write_landmark_table(frames_to_table([]), tmp_path / "s.parquet")
    with pytest.raises(FileNotFoundError, match="run_extract"):
        compute_and_save_features(table_path, load_config())


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="run scripts/download_models.py")
def test_process_sequence_writes_all_outputs(tmp_path):
    portrait = cv2.imread(
        str(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    )
    frames = [portrait] * 3 + [np.zeros_like(portrait)] * 2 + [portrait] * 3
    paths = []
    for i, frame in enumerate(frames):
        path = tmp_path / "frames" / f"{i}.jpg"
        path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(path), frame)
        paths.append(str(path))
    out = tmp_path / "processed" / "nthu_ddd" / "001" / "glasses_yawning.parquet"

    summary = process_sequence(
        SequenceJob(
            dataset="nthu_ddd",
            subject_id="001",
            session_id="glasses_yawning",
            frame_paths=tuple(paths),
            fps=30.0,
            out_path=out,
            config=load_config(),
        )
    )

    assert summary == {
        "subject_id": "001",
        "session_id": "glasses_yawning",
        "frames": 8,
        "fps": 30.0,
        "failure_rate": pytest.approx(2 / 8),
        "longest_gap_frames": 2,
        "low_confidence": False,
    }
    meta = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert (meta["subject"], meta["session"], meta["fps"]) == (
        "001",
        "glasses_yawning",
        30.0,
    )
    features = pd.read_parquet(features_path(out))
    assert len(features) == 8
    assert features["held"].tolist() == [False] * 3 + [True] * 2 + [False] * 3
    assert out.with_suffix(".features.meta.json").is_file()
