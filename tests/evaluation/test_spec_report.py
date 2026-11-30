import pandas as pd

from drowsiness.evaluation.spec_report import (
    FAIL,
    INSUFFICIENT,
    NOT_MEASURED,
    PASS,
    accuracy_spec,
    calibration_spec,
    device_specs,
    render_markdown,
)


def conditions(accuracy, lo, subjects, condition="day"):
    return pd.DataFrame(
        [
            {
                "condition": condition,
                "accuracy": accuracy,
                "accuracy_lo": lo,
                "accuracy_hi": min(1.0, accuracy + 0.05),
                "subjects": subjects,
                "n": 400,
                "recall": 0.8,
                "specificity": 0.8,
                "balanced_accuracy": 0.8,
                "drowsy_rate": 0.5,
            }
        ]
    )


def verdict(*args, **kw):
    return accuracy_spec(
        "Spec 6", "day", 0.75, *args, source="cv", min_subjects=10, **kw
    ).verdict


def test_accuracy_verdicts():
    assert verdict(conditions(0.82, 0.78, 30)) == PASS
    assert verdict(conditions(0.70, 0.60, 30)) == FAIL
    assert verdict(conditions(0.80, 0.70, 30)) == INSUFFICIENT  # CI reaches below
    assert verdict(conditions(0.90, 0.85, 3)) == INSUFFICIENT  # too few people
    assert verdict(conditions(0.90, 0.85, 30, condition="night")) == NOT_MEASURED
    assert verdict(None) == NOT_MEASURED


def session(start_s, ok):
    return {"calibration_start_s": start_s, "calibration": {"is_acceptable": ok}}


def test_calibration_spec_from_dataset_and_device():
    meta = {"sessions": {"a": session(0.0, True), "b": session(0.0, True)}}
    assert calibration_spec(meta, None, limit_s=30, duration_s=30).verdict == PASS
    meta["sessions"]["c"] = session(12.0, True)  # searched slice ends at 42 s
    result = calibration_spec(meta, None, limit_s=30, duration_s=30)
    assert result.verdict == FAIL and "2/3" in result.evidence
    pooled = {"sources": {"x": {"sessions": {"a": session(0.0, True)}}}}
    assert calibration_spec(pooled, None, limit_s=30, duration_s=30).verdict == PASS
    retry = {"calibrations": [{"is_acceptable": False}, {"is_acceptable": True}]}
    assert calibration_spec(None, retry, limit_s=30, duration_s=30).verdict == FAIL
    assert calibration_spec(None, None, limit_s=30, duration_s=30).verdict == (
        NOT_MEASURED
    )


def test_device_specs():
    device = {
        "sustained_fps": 22.0,
        "duration_s": 600.0,
        "latency": {"total": {"mean_ms": 40.0, "p95_ms": 80.0}},
        "source": "camera:0",
    }
    fps, latency = device_specs(device, min_fps=15, max_frame_ms=67)
    assert (fps.verdict, latency.verdict) == (PASS, FAIL)
    assert [r.verdict for r in device_specs(None, min_fps=15, max_frame_ms=67)] == [
        NOT_MEASURED,
        NOT_MEASURED,
    ]


def test_render_markdown():
    text = render_markdown(
        "T",
        [accuracy_spec("Spec 6", "day", 0.75, None, source="x", min_subjects=1)],
        ["a note"],
    )
    assert "| Spec 6 |" in text and "**NOT MEASURED**" in text and "- a note" in text
