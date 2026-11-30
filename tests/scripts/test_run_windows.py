import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from drowsiness.config import PROJECT_ROOT, load_config

FPS = 10.0


def load_script():
    path = PROJECT_ROOT / "scripts" / "run_windows.py"
    spec = importlib.util.spec_from_file_location("run_windows", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_session(root, subject, session, seconds, ear=0.3):
    """Phase 2-style feature table + landmark meta for a clean session."""
    n = round(seconds * FPS)
    ear = np.full(n, ear) if np.isscalar(ear) else ear
    stream = pd.DataFrame(
        {
            "frame_index": np.arange(n),
            "timestamp_ms": np.round(np.arange(n) * 1000 / FPS).astype(int),
            "face_detected": True,
            "ear_left": ear,
            "ear_right": ear,
            "ear": ear,
            "mar": 0.01,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "held": False,
        }
    )
    folder = root / subject
    folder.mkdir(parents=True, exist_ok=True)
    stream.to_parquet(folder / f"{session}.features.parquet", index=False)
    meta = {"fps": FPS, "decoded_frames": n}
    (folder / f"{session}.meta.json").write_text(json.dumps(meta), encoding="utf-8")


@pytest.fixture
def dataset(tmp_path):
    processed = tmp_path / "processed"
    root = processed / "demo"
    # s01/a: 90 s, eyes droop to ear 0.15 (norm 0.5) from 60 s on
    ear_a = np.full(900, 0.3)
    ear_a[600:] = 0.15
    write_session(root, "s01", "a", 90, ear=ear_a)
    write_session(root, "s02", "b", 90)
    write_session(root, "s02", "c", 20)  # shorter than calibration -> skipped

    labels = tmp_path / "labels.csv"
    labels.write_text(
        "subject_id,session_id,start_ms,end_ms,label\n"
        "s01,a,0,60000,0\ns01,a,60000,90000,1\ns02,b,0,90000,0\n",
        encoding="utf-8",
    )
    sessions = tmp_path / "sessions.csv"
    sessions.write_text(
        "subject_id,session_id,lighting\ns01,a,day\ns02,b,night\ns02,c,night\n",
        encoding="utf-8",
    )

    config = load_config()
    config["paths"]["processed_dir"] = str(processed)
    config["windowing"].update(window_s=10, step_s=5)
    config["calibration"]["duration_s"] = 30
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return dict(root=root, labels=labels, sessions=sessions, config=config_path)


def run(dataset, *extra):
    return load_script().main(
        [
            "--dataset", "demo",
            "--labels", str(dataset["labels"]),
            "--sessions", str(dataset["sessions"]),
            "--config", str(dataset["config"]),
            *extra,
        ]
    )  # fmt: skip


def test_builds_windows_table(dataset):
    out = run(dataset)

    assert out == dataset["root"] / "windows.parquet"
    table = pd.read_parquet(out)
    # Each 90 s session: skip 30 s calibration -> 600 frames -> (600-100)/50+1 = 11
    assert len(table) == 22
    assert table.groupby("session_id").size().to_dict() == {"a": 11, "b": 11}
    assert set(table.loc[table.session_id == "b", "lighting"]) == {"night"}
    assert table["start_frame"].min() == 300  # nothing from the calibration period
    assert table["usable"].all()

    a = table[table.session_id == "a"].set_index("window_index")
    # window k spans [30 + 5k, 40 + 5k) s; drowsy from 60 s. Windows 0-4 are
    # alert, window 5 (55-65 s) is exactly half drowsy -> drowsy at the 0.5
    # cutoff, windows 6-10 are fully drowsy.
    assert a["label"].tolist() == [0] * 5 + [1] * 6
    assert a.loc[5, "label_fraction"] == pytest.approx(0.5)
    assert a.loc[0, "ear_norm_mean"] == pytest.approx(1.0)  # 0.3 / baseline 0.3
    assert a.loc[10, "ear_norm_mean"] == pytest.approx(0.5)
    assert a.loc[10, "perclos"] == 1.0


def test_writes_report_with_skipped_session(dataset):
    out = run(dataset)
    meta = json.loads(out.with_name("windows.meta.json").read_text(encoding="utf-8"))

    assert meta["windows"] == 22
    assert meta["labeled_windows"] == 22
    assert meta["drowsy_windows"] == 6
    assert meta["skipped_sessions"] == ["s02/c"]
    reasons = meta["sessions"]["s02/c"]["calibration"]["rejection_reasons"]
    assert reasons == ["calibration_window_too_short"]
    assert meta["condition_columns"] == ["lighting"]


def test_refuses_to_overwrite(dataset):
    run(dataset)
    with pytest.raises(FileExistsError):
        run(dataset)
    run(dataset, "--overwrite")


def test_session_missing_from_sessions_file_raises(dataset):
    dataset["sessions"].write_text(
        "subject_id,session_id,lighting\ns01,a,day\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="s02/b is missing"):
        run(dataset)


def test_no_feature_tables_raises(dataset, tmp_path):
    config = yaml.safe_load(dataset["config"].read_text(encoding="utf-8"))
    config["paths"]["processed_dir"] = str(tmp_path / "empty")
    dataset["config"].write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="features.parquet"):
        run(dataset)


def test_reference_calibration_uses_the_alert_recording(dataset, tmp_path):
    # s03 is droopy-eyed from the first frame of "drowsy" (EAR 0.15) and alert
    # in "alert" (EAR 0.3). Self-calibration would call 0.15 normal.
    write_session(dataset["root"], "s03", "alert", 40, ear=0.3)
    write_session(dataset["root"], "s03", "drowsy", 40, ear=0.15)
    with dataset["labels"].open("a", encoding="utf-8") as f:
        f.write("s03,alert,0,40000,0\ns03,drowsy,0,40000,1\n")
    with dataset["sessions"].open("a", encoding="utf-8") as f:
        f.write("s03,alert,day\ns03,drowsy,day\n")
    calibration = tmp_path / "calibration.csv"
    calibration.write_text(
        "subject_id,session_id,calibration_session_id\n"
        "s03,alert,alert\ns03,drowsy,alert\n",
        encoding="utf-8",
    )

    out = run(dataset, "--calibration", str(calibration))
    table = pd.read_parquet(out)
    meta = json.loads(out.with_name("windows.meta.json").read_text(encoding="utf-8"))

    drowsy = table[(table.subject_id == "s03") & (table.session_id == "drowsy")]
    # Reference-calibrated: windowed from 0 s -> (400 - 100) / 50 + 1 = 7 windows
    assert len(drowsy) == 7
    assert drowsy["start_frame"].min() == 0
    assert drowsy["ear_norm_mean"].to_numpy() == pytest.approx(0.5)  # 0.15 / 0.3
    assert (drowsy["perclos"] == 1.0).all()
    # The alert session calibrates on itself: its first 30 s are not windowed.
    alert = table[(table.subject_id == "s03") & (table.session_id == "alert")]
    assert alert["start_frame"].min() == 300
    assert meta["sessions"]["s03/drowsy"]["calibration_session"] == "alert"
    assert meta["sessions"]["s01/a"]["calibration_session"] == "a"  # unmapped


def test_missing_reference_session_raises(dataset, tmp_path):
    calibration = tmp_path / "calibration.csv"
    calibration.write_text(
        "subject_id,session_id,calibration_session_id\ns01,a,ghost\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="s01/ghost"):
        run(dataset, "--calibration", str(calibration))


def test_reference_calibration_searches_the_most_stable_window(dataset, tmp_path):
    # s04's alert recording: 30 s of talking (EAR 0.2/0.4) then 40 s steady 0.3.
    noisy_then_steady = np.concatenate([np.tile([0.2, 0.4], 150), np.full(400, 0.3)])
    write_session(dataset["root"], "s04", "alert", 70, ear=noisy_then_steady)
    write_session(dataset["root"], "s04", "yawning", 40, ear=0.3)
    with dataset["labels"].open("a", encoding="utf-8") as f:
        f.write("s04,alert,0,70000,0\ns04,yawning,0,40000,1\n")
    with dataset["sessions"].open("a", encoding="utf-8") as f:
        f.write("s04,alert,day\ns04,yawning,day\n")
    calibration = tmp_path / "calibration.csv"
    calibration.write_text(
        "subject_id,session_id,calibration_session_id\n"
        "s04,alert,alert\ns04,yawning,alert\n",
        encoding="utf-8",
    )

    out = run(dataset, "--calibration", str(calibration))
    meta = json.loads(out.with_name("windows.meta.json").read_text(encoding="utf-8"))
    table = pd.read_parquet(out)

    # First 30 s window whose quartiles avoid the 0.2/0.4 tails starts at 16 s.
    assert meta["sessions"]["s04/alert"]["calibration_start_s"] == 16.0
    assert meta["sessions"]["s04/yawning"]["calibration_start_s"] == 16.0
    assert meta["sessions"]["s04/alert"]["calibration"]["ear_baseline"] == 0.3
    # The reference's windows overlapping its calibration (16-46 s) are dropped.
    alert = table[(table.subject_id == "s04") & (table.session_id == "alert")]
    assert (alert["start_ms"] // 1000).tolist() == [0, 5, 50, 55, 60]
    yawning = table[(table.subject_id == "s04") & (table.session_id == "yawning")]
    assert len(yawning) == 7  # windowed from 0 s


def test_dataset_can_fix_the_enrollment_slice(dataset, tmp_path):
    # Same noisy-then-steady reference as above, but the dataset disables the
    # search (as UTA-RLDD does): the first 30 s are used, and rejected.
    noisy_then_steady = np.concatenate([np.tile([0.2, 0.4], 150), np.full(400, 0.3)])
    write_session(dataset["root"], "s04", "alert", 70, ear=noisy_then_steady)
    with dataset["sessions"].open("a", encoding="utf-8") as f:
        f.write("s04,alert,day\n")
    calibration = tmp_path / "calibration.csv"
    calibration.write_text(
        "subject_id,session_id,calibration_session_id\ns04,alert,alert\n",
        encoding="utf-8",
    )
    config = yaml.safe_load(dataset["config"].read_text(encoding="utf-8"))
    config["datasets"]["demo"] = {"calibration_search_step_s": None}
    dataset["config"].write_text(yaml.safe_dump(config), encoding="utf-8")

    out = run(dataset, "--calibration", str(calibration))
    meta = json.loads(out.with_name("windows.meta.json").read_text(encoding="utf-8"))

    assert meta["sessions"]["s04/alert"]["calibration_start_s"] == 0.0
    assert not meta["sessions"]["s04/alert"]["calibration"]["is_acceptable"]
    assert "s04/alert" in meta["skipped_sessions"]
