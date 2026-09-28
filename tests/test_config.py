from pathlib import Path

import pytest

from drowsiness.config import (
    PROJECT_ROOT,
    REQUIRED_SECTIONS,
    ConfigError,
    load_config,
    require,
    resolve_path,
)


def test_default_config_loads_with_all_sections():
    config = load_config()
    for section in REQUIRED_SECTIONS:
        assert section in config


def test_default_config_split_ratios_sum_to_one():
    ratios = require(load_config(), "split.ratios")
    assert sum(ratios.values()) == pytest.approx(1.0)


def test_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_non_mapping_root_raises(tmp_path: Path):
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(path)


def test_missing_section_raises(tmp_path: Path):
    path = tmp_path / "partial.yaml"
    path.write_text("seed: 1\npaths: {}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="windowing"):
        load_config(path)


def test_require_returns_nested_value():
    config = {"windowing": {"window_s": 30}}
    assert require(config, "windowing.window_s") == 30


def test_require_raises_on_missing_key():
    config = {"windowing": {"window_s": 30}}
    with pytest.raises(ConfigError, match="step_s"):
        require(config, "windowing.step_s")


def test_require_raises_when_descending_into_a_leaf():
    config = {"seed": 42}
    with pytest.raises(ConfigError):
        require(config, "seed.value")


def test_resolve_path_relative_and_absolute(tmp_path: Path):
    assert resolve_path("data/raw") == PROJECT_ROOT / "data" / "raw"
    assert resolve_path(tmp_path) == tmp_path
