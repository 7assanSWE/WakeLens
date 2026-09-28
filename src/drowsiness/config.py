"""Load and validate the project configuration (``configs/default.yaml``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

REQUIRED_SECTIONS = (
    "seed",
    "paths",
    "datasets",
    "landmarks",
    "features",
    "calibration",
    "windowing",
    "split",
    "models",
)


class ConfigError(ValueError):
    """Raised when the configuration file is malformed or missing a key."""


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML config and check that every required section is present.

    Args:
        path: Config file to load. Defaults to ``configs/default.yaml``.

    Returns:
        The parsed configuration as a nested dict.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ConfigError: If the file is not a mapping or lacks a required section.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ConfigError(f"Config root must be a mapping: {config_path}")

    missing = [section for section in REQUIRED_SECTIONS if section not in config]
    if missing:
        raise ConfigError(f"Config {config_path} is missing sections: {missing}")

    return config


def require(config: dict[str, Any], dotted_key: str) -> Any:  # noqa: ANN401
    """Fetch a nested config value by dotted key, raising if any part is missing.

    Use this instead of ``dict.get`` with a default, so a missing key fails
    loudly rather than silently falling back to a value nobody chose.

    Args:
        config: Parsed configuration from :func:`load_config`.
        dotted_key: Path such as ``"windowing.window_s"``.

    Returns:
        The value stored at that key.

    Raises:
        ConfigError: If any segment of the key is missing.
    """
    node: Any = config
    for i, part in enumerate(dotted_key.split(".")):
        if not isinstance(node, dict) or part not in node:
            found = ".".join(dotted_key.split(".")[:i]) or "<root>"
            raise ConfigError(
                f"Missing config key '{dotted_key}' (no '{part}' under {found})"
            )
        node = node[part]
    return node


def resolve_path(value: str | Path) -> Path:
    """Resolve a path from the config against the project root.

    Args:
        value: Absolute path, or a path relative to the project root.

    Returns:
        An absolute path.
    """
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path
