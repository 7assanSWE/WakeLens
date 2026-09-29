import importlib.util

import pandas as pd
import pytest
import yaml

from drowsiness.config import PROJECT_ROOT, load_config


def load_script(name: str):
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config_path(tmp_path):
    config = load_config()
    config["paths"]["processed_dir"] = str(tmp_path / "processed")
    config["paths"]["raw_dir"] = str(tmp_path / "raw")
    config["windowing"].update(window_s=10, step_s=5)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_generates_a_dataset_run_windows_can_consume(tmp_path, config_path):
    args = ["--subjects", "4", "--duration-s", "90", "--config", str(config_path)]
    out = load_script("make_synthetic_dataset").main(args)

    assert out == tmp_path / "processed" / "synthetic"
    assert len(list(out.glob("*/*.features.parquet"))) == 8
    assert (tmp_path / "raw" / "synthetic" / "labels.csv").is_file()

    windows_path = load_script("run_windows").main(
        [
            "--dataset", "synthetic",
            "--labels", str(tmp_path / "raw/synthetic/labels.csv"),
            "--sessions", str(tmp_path / "raw/synthetic/sessions.csv"),
            "--config", str(config_path),
        ]
    )  # fmt: skip
    windows = pd.read_parquet(windows_path)
    assert set(windows["label"].dropna()) == {0, 1}
    assert set(windows["lighting"]) == {"day", "night"}
    assert windows["subject_id"].nunique() == 4


def test_refuses_to_overwrite(config_path):
    script = load_script("make_synthetic_dataset")
    args = ["--subjects", "3", "--duration-s", "60", "--config", str(config_path)]
    script.main(args)
    with pytest.raises(FileExistsError):
        script.main(args)
    script.main([*args, "--overwrite"])
