import importlib.util
import json

import pandas as pd
import yaml

from drowsiness.config import PROJECT_ROOT, load_config


def load_script():
    path = PROJECT_ROOT / "scripts" / "summarize_field_tests.py"
    spec = importlib.util.spec_from_file_location("summarize_field_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_writes_summary_with_offline_comparison(tmp_path):
    reports = tmp_path / "reports"
    run = reports / "device" / "20261001-090000"
    run.mkdir(parents=True)
    (run / "summary.json").write_text(
        json.dumps(
            {
                "tag": "long_run",
                "source": "camera:0",
                "frames": 100,
                "duration_s": 700.0,
                "sustained_fps": 25.0,
                "latency": {"total": {"mean_ms": 10.0, "p95_ms": 14.0}},
                "calibrations": [{"is_acceptable": True}],
                "alert_events": [],
                "stop_reason": "duration reached",
                "conditions": {"lighting": "night"},
            }
        ),
        encoding="utf-8",
    )
    (reports / "demo").mkdir(parents=True)
    pd.DataFrame({"split": ["test"], "condition": ["day"], "accuracy": [0.879]}).to_csv(
        reports / "demo" / "day_night_report.csv", index=False
    )

    config = load_config()
    config["paths"]["reports_dir"] = str(reports)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    script = load_script()
    out = script.main(["--dataset", "demo", "--config", str(config_path)])

    text = out.read_text(encoding="utf-8")
    assert out == reports / "field_test_summary.md"
    assert "| 20261001-090000 | long_run | camera:0 | - | night | 11.7 | 100 |" in text
    assert "Multi-hour continuous run: not run yet" not in text  # a long_run exists
    assert "No fresh-subject field test has been run" in text
    assert script.offline_values(
        reports / "demo" / "day_night_report.csv", "accuracy"
    ) == {"day": 0.879}
    assert script.offline_values(reports / "nope.csv", "accuracy") == {}


def test_night_baseline_follows_the_switch(tmp_path):
    reports = tmp_path / "reports"
    for dataset, rows in {
        "day_ds": {"condition": ["day", "night"], "accuracy": [0.879, 0.5]},
        "night_ds": {"condition": ["day", "night"], "accuracy": [1.0, 0.715]},
    }.items():
        (reports / dataset).mkdir(parents=True)
        pd.DataFrame({"split": ["test", "test"], **rows}).to_csv(
            reports / dataset / "day_night_report.csv", index=False
        )
    config = load_config()
    config["deploy"]["switch"]["night_dataset"] = "night_ds"
    script = load_script()

    on = script.device_offline_values(config, reports, "day_ds", "accuracy")
    assert on == {"day": 0.879, "night": 0.715}

    config["deploy"]["switch"]["enabled"] = False
    off = script.device_offline_values(config, reports, "day_ds", "accuracy")
    assert off == {"day": 0.879, "night": 0.5}
