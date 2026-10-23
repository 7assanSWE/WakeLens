import importlib.util
import json

import pandas as pd
import pytest
import yaml

from drowsiness.config import PROJECT_ROOT, load_config
from drowsiness.datasets.split import SplitMismatchError


def load_script():
    path = PROJECT_ROOT / "scripts" / "combine_datasets.py"
    spec = importlib.util.spec_from_file_location("combine_datasets", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config_path(tmp_path):
    config = load_config()
    config["paths"].update(
        processed_dir=str(tmp_path / "processed"), splits_dir=str(tmp_path / "splits")
    )
    (tmp_path / "splits").mkdir()
    for name, subjects in {"a": ["1", "2", "3"], "b": ["4", "5", "6"]}.items():
        (tmp_path / "processed" / name).mkdir(parents=True)
        pd.DataFrame({"subject_id": subjects, "lighting": "day"}).to_parquet(
            tmp_path / "processed" / name / "windows.parquet"
        )
        splits = dict(
            zip(["train", "val", "test"], [[s] for s in subjects], strict=True)
        )
        (tmp_path / "splits" / f"{name}_split.json").write_text(
            json.dumps(
                {
                    "dataset": name,
                    "seed": 42,
                    "ratios": config["split"]["ratios"],
                    "splits": splits,
                }
            )
        )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return str(path)


def test_dataset_order_does_not_break_the_frozen_split(tmp_path, config_path):
    script = load_script()
    script.main(["--datasets", "a", "b", "--output", "ab", "--config", config_path])
    script.main(["--datasets", "b", "a", "--output", "ab", "--config", config_path])

    split = json.loads((tmp_path / "splits" / "ab_split.json").read_text())
    split["splits"]["test"] = ["a-1", "b-6"]  # a-1 really is in train
    (tmp_path / "splits" / "ab_split.json").write_text(json.dumps(split))
    with pytest.raises(SplitMismatchError):
        script.main(["--datasets", "a", "b", "--output", "ab", "--config", config_path])
