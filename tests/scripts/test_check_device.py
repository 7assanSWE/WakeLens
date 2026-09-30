import importlib.util

import yaml

from drowsiness.config import PROJECT_ROOT, load_config


def load_script():
    path = PROJECT_ROOT / "scripts" / "check_device.py"
    spec = importlib.util.spec_from_file_location("check_device", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reports_missing_model_as_not_ready(tmp_path, capsys):
    config = load_config()
    config["paths"].update(
        reports_dir=str(tmp_path / "r"), exported_dir=str(tmp_path / "e")
    )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    status = load_script().main(["--config", str(path), "--no-camera"])

    out = capsys.readouterr().out
    assert status == 1
    assert "[OK  ] Python >= 3.11" in out
    assert "[OK  ] import cv2" in out
    assert "[FAIL] Deployable model" in out
    assert "Not ready: Deployable model" in out
    assert "GPIO library" in out  # informational without --gpio


def test_gpio_becomes_required_with_flag(tmp_path):
    config = load_config()
    config["paths"].update(reports_dir=str(tmp_path / "r"))
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    script = load_script()
    checks = script.run_checks(
        script.parse_args(["--config", str(path), "--no-camera", "--gpio"])
    )
    gpio = [c for c in checks if c[0] == "GPIO library"][0]
    assert gpio[2] is True  # required
