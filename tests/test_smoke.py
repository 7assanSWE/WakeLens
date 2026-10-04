import importlib
import pkgutil

import pytest

import drowsiness

# Modules that drive board hardware as soon as they are imported.
BOARD_ONLY = {"drowsiness.deploy.warning_controller": "Jetson.GPIO"}

EXPECTED_SUBPACKAGES = [
    "landmarks",
    "features",
    "calibration",
    "windowing",
    "datasets",
    "models",
    "evaluation",
    "embedded",
    "deploy",
    "collection",
]


def _importable(name: str) -> bool:
    try:
        importlib.import_module(name)
    except Exception:  # Jetson.GPIO raises various errors off the board
        return False
    return True


@pytest.mark.parametrize("name", EXPECTED_SUBPACKAGES)
def test_expected_subpackage_imports(name: str):
    module = importlib.import_module(f"drowsiness.{name}")
    assert hasattr(module, "__path__"), f"drowsiness.{name} is not a package"


def test_every_module_under_drowsiness_imports():
    found = [
        info.name
        for info in pkgutil.walk_packages(drowsiness.__path__, prefix="drowsiness.")
    ]
    assert found, "no modules discovered under drowsiness"
    for name in found:
        if name in BOARD_ONLY and not _importable(BOARD_ONLY[name]):
            continue  # not on a Jetson
        importlib.import_module(name)
