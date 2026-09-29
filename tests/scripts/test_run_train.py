import importlib.util
import json

import pandas as pd
import pytest
import yaml

from drowsiness.config import PROJECT_ROOT, load_config
from drowsiness.datasets.split import LeakageError, SplitMismatchError


def load_script():
    path = PROJECT_ROOT / "scripts" / "run_train.py"
    spec = importlib.util.spec_from_file_location("run_train", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def setup(tmp_path):
    rows = [
        {
            "subject_id": f"s{i:02d}",
            "session_id": "a",
            "window_index": k,
            "usable": True,
            "label": k % 2,
        }
        for i in range(10)
        for k in range(4)
    ]
    root = tmp_path / "processed" / "demo"
    root.mkdir(parents=True)
    windows = pd.DataFrame(rows)
    windows["label"] = windows["label"].astype("Int64")
    windows.to_parquet(root / "windows.parquet", index=False)

    config = load_config()
    config["paths"]["processed_dir"] = str(tmp_path / "processed")
    config["paths"]["splits_dir"] = str(tmp_path / "splits")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return dict(
        args=["--dataset", "demo", "--config", str(config_path)],
        split_file=tmp_path / "splits" / "demo_split.json",
    )


@pytest.fixture
def run_train(monkeypatch):
    """The script with train_models replaced by a spy."""
    module = load_script()
    calls = []
    monkeypatch.setattr(module, "train_models", lambda w, c: calls.append(w))
    module.calls = calls
    return module


def test_first_run_creates_split_and_trains(setup, run_train):
    windows = run_train.main(setup["args"])

    assert setup["split_file"].is_file()
    assert windows.groupby("subject_id")["split"].nunique().max() == 1
    assert windows["split"].value_counts().to_dict() == {
        "train": 28,
        "val": 8,
        "test": 4,
    }
    assert len(run_train.calls) == 1  # training reached


def test_second_run_reuses_frozen_split(setup, run_train):
    first = run_train.main(setup["args"])
    content = setup["split_file"].read_bytes()
    second = run_train.main(setup["args"])

    assert setup["split_file"].read_bytes() == content
    pd.testing.assert_series_equal(first["split"], second["split"])


def test_leaky_split_aborts_before_training(setup, run_train):
    run_train.main(setup["args"])
    run_train.calls.clear()

    # Corrupt the frozen split: put a training subject into test as well.
    payload = json.loads(setup["split_file"].read_text(encoding="utf-8"))
    payload["splits"]["test"].append(payload["splits"]["train"][0])
    setup["split_file"].write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(LeakageError, match="more than one split"):
        run_train.main(setup["args"])
    assert run_train.calls == []  # training never started


def test_changed_seed_aborts_before_training(setup, run_train, tmp_path):
    run_train.main(setup["args"])
    run_train.calls.clear()
    config_path = tmp_path / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["seed"] = 7
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(SplitMismatchError):
        run_train.main(setup["args"])
    assert run_train.calls == []


def test_missing_windows_table_raises(setup, run_train, tmp_path):
    (tmp_path / "processed" / "demo" / "windows.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="run_windows"):
        run_train.main(setup["args"])
