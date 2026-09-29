import importlib
import pkgutil

import pytest

import drowsiness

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
        importlib.import_module(name)
