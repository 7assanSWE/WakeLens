import json

import pandas as pd
import pytest

from drowsiness.datasets.index import load_folds, sha256_file, write_index


def entry(tmp_path):
    root = tmp_path / "idx"
    return {
        "root": str(root),
        "videos_dir": str(tmp_path / "videos"),
        "labels_path": str(root / "labels.csv"),
        "sessions_path": str(root / "sessions.csv"),
        "calibration_path": str(root / "calibration.csv"),
        "source_url": "https://example.org",
        "license_note": "research only",
    }


def write(tmp_path, **kw):
    (tmp_path / "videos").mkdir(exist_ok=True)
    (tmp_path / "videos" / "a.mov").write_bytes(b"abc")
    return write_index(
        entry(tmp_path),
        dataset="demo",
        sequences=pd.DataFrame(
            [
                {
                    "subject_id": "d-1",
                    "session_id": "level0",
                    "video": "a.mov",
                    "fps": 30.0,
                    "frames": 3,
                    "fps_override": None,
                }
            ]
        ),
        labels=pd.DataFrame(
            [
                {
                    "subject_id": "d-1",
                    "session_id": "level0",
                    "start_ms": 0,
                    "end_ms": 100,
                    "label": 0,
                }
            ]
        ),
        sessions=pd.DataFrame([{"subject_id": "d-1", "session_id": "level0"}]),
        calibration=pd.DataFrame(
            columns=["subject_id", "session_id", "calibration_session_id"]
        ),
        **kw,
    )


def test_writes_contracts_manifest_and_folds(tmp_path):
    root = write(tmp_path, folds={"1": ["d-1"]}, checksums=True)
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["subjects"] == ["d-1"]
    assert manifest["license_note"] == "research only"
    assert manifest["files"] == [
        {"path": "a.mov", "bytes": 3, "sha256": sha256_file(tmp_path / "videos/a.mov")}
    ]
    assert load_folds(root / "folds.json") == {"1": ["d-1"]}
    assert pd.read_csv(root / "sequences.csv")["video"].tolist() == ["a.mov"]


def test_refuses_to_overwrite_without_flag(tmp_path):
    write(tmp_path)
    with pytest.raises(FileExistsError):
        write(tmp_path)
    write(tmp_path, overwrite=True)


def test_load_folds_rejects_subject_in_two_folds(tmp_path):
    path = tmp_path / "folds.json"
    path.write_text(json.dumps({"1": ["a"], "2": ["a"]}))
    with pytest.raises(ValueError, match="fold 1 and 2"):
        load_folds(path)
