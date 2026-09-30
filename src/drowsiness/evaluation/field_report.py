"""Turn live-run logs into the Phase 12 field-test summary (markdown).

Runs are the ``<reports_dir>/device/<timestamp>/`` folders written by
run_device.py and run_field_test.py. Replayed runs (``source`` starting with
``replay:``) are listed for reference but never count as field tests.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from drowsiness.evaluation.field import alert_timing, scored_windows, window_metrics

# Tag -> (description, minimum wall-clock duration in seconds).
REQUIRED_TESTS: dict[str, tuple[str, float]] = {
    "fresh_subject": ("Fresh subject through the scripted protocol", 0.0),
    "day_night_transition": ("Day-to-night lighting transition", 0.0),
    "long_run": ("Multi-hour continuous run", 2 * 3600.0),
}
DEVICE_RUN_S = 600.0  # Phase 11: >= 10 minutes on a live camera without crashing
CLEAN_STOPS = ("duration reached", "stopped by user", "finished")


def is_replay(summary: Mapping[str, Any]) -> bool:
    """True for runs fed by recorded frames rather than a camera."""
    return str(summary.get("source", "")).startswith("replay:")


def load_run(
    run_dir: Path, label_min_fraction: float, threshold: float
) -> dict[str, Any]:
    """Read one run and score it if it has ground truth.

    Returns:
        The run's summary plus ``run`` (folder name), and for runs with a
        ``truth_label`` column: ``window_metrics`` and ``alert_timing``.
    """
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    run = {"run": run_dir.name, **summary}
    frames_path = run_dir / "frames.csv"
    if frames_path.is_file():
        frames = pd.read_csv(frames_path)
        has_truth = "truth_label" in frames and frames["truth_label"].notna().any()
        if has_truth and summary.get("fps") and summary.get("window_s"):
            window_frames = round(summary["window_s"] * summary["fps"])
            windows = scored_windows(frames, window_frames, label_min_fraction)
            run["window_metrics"] = window_metrics(windows, threshold)
            run["alert_timing"] = alert_timing(frames)
    return run


def load_runs(
    device_dir: Path, label_min_fraction: float, threshold: float
) -> list[dict]:
    """Every run folder with a summary, oldest first."""
    if not device_dir.is_dir():
        return []
    return [
        load_run(d, label_min_fraction, threshold)
        for d in sorted(device_dir.iterdir())
        if (d / "summary.json").is_file()
    ]


def _fmt(value: Any, digits: int = 3) -> str:  # noqa: ANN401
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _lighting(run: Mapping[str, Any]) -> str:
    return str(run.get("conditions", {}).get("lighting", "-"))


def render_markdown(
    runs: Sequence[Mapping[str, Any]],
    *,
    targets: Mapping[str, float],
    target_metric: str,
    offline: Mapping[str, float],
    generated: datetime,
) -> str:
    """The field-test summary as markdown.

    Args:
        runs: Loaded runs (:func:`load_runs`).
        targets: Phase 8 targets per lighting condition.
        target_metric: Metric the targets apply to (e.g. ``accuracy``).
        offline: Offline test-split value of ``target_metric`` per lighting
            condition (from ``day_night_report.csv``), for the gap.
        generated: Timestamp printed in the header.
    """
    field_runs = [r for r in runs if not is_replay(r)]
    lines = [
        "# Field test summary",
        "",
        f"Generated {generated:%Y-%m-%d %H:%M} from {len(runs)} logged run(s) "
        f"({len(field_runs)} on a live camera, {len(runs) - len(field_runs)} "
        "replayed). Replayed runs feed recorded frames instead of a camera; they "
        "exercise the software but are **not field tests** and never count below.",
        "",
        "## Coverage",
        "",
        "| Test | Required | Qualifying runs | Status |",
        "| --- | --- | --- | --- |",
    ]
    device_ok = [
        r
        for r in field_runs
        if r.get("duration_s", 0) >= DEVICE_RUN_S
        and r.get("stop_reason") in CLEAN_STOPS
    ]
    lines.append(
        "| Phase 11 device run | >= 10 min on a live camera, clean stop | "
        f"{len(device_ok)} | {'done' if device_ok else 'NOT RUN YET'} |"
    )
    for tag, (description, min_s) in REQUIRED_TESTS.items():
        qualifying = [
            r
            for r in field_runs
            if r.get("tag") == tag and r.get("duration_s", 0) >= min_s
        ]
        need = f"tag `{tag}`" + (f", >= {min_s / 3600:.0f} h" if min_s else "")
        status = "done" if qualifying else "NOT RUN YET"
        lines.append(f"| {description} | {need} | {len(qualifying)} | {status} |")

    lines += [
        "",
        "## Runs",
        "",
        "| Run | Test | Source | Subject | Lighting | Minutes | Frames | FPS | "
        "Latency mean / p95 (ms) | Calibration | Alerts | Stop |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in runs:
        total = r.get("latency", {}).get("total", {})
        calibrations = r.get("calibrations", [])
        accepted = sum(bool(c.get("is_acceptable")) for c in calibrations)
        lines.append(
            f"| {r['run']} | {r.get('tag', '-')} | {r.get('source', '-')} | "
            f"{r.get('subject_id', '-')} | {_lighting(r)} | "
            f"{r.get('duration_s', 0) / 60:.1f} | {r.get('frames', 0)} | "
            f"{_fmt(r.get('sustained_fps'), 1)} | "
            f"{_fmt(total.get('mean_ms'), 1)} / {_fmt(total.get('p95_ms'), 1)} | "
            f"{accepted}/{len(calibrations)} accepted | "
            f"{len(r.get('alert_events', []))} changes | "
            f"{r.get('stop_reason') or 'ended abnormally'} |"
        )

    lines += [
        "",
        "## Latency by stage (mean / p95 ms)",
        "",
        "| Run | Capture | Landmarks | Features | Classify | Alert |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in runs:
        latency = r.get("latency", {})
        cells = [
            f"{_fmt(latency.get(s, {}).get('mean_ms'), 1)} / "
            f"{_fmt(latency.get(s, {}).get('p95_ms'), 1)}"
            for s in ("capture", "landmarks", "features", "classify", "alert")
        ]
        lines.append(f"| {r['run']} | " + " | ".join(cells) + " |")

    scored = [r for r in runs if r.get("window_metrics")]
    lines += ["", f"## Accuracy against the Phase 8 targets ({target_metric})", ""]
    findings: list[str] = []
    if scored:
        lines += [
            "| Run | Field? | Lighting | Windows | Field value | Target | Meets | "
            "Offline test value | Field - offline | Drowsy segments detected | "
            "Mean detection delay (s) | False-alert time (s) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in scored:
            m, timing = r["window_metrics"], r.get("alert_timing", {})
            lighting = _lighting(r)
            value = m.get(target_metric)
            target = targets.get(lighting)
            meets = (
                "-"
                if target is None or value is None
                else ("yes" if value >= target else "NO")
            )
            off = offline.get(lighting)
            gap = None if off is None or value is None else value - off
            field_run = not is_replay(r)
            lines.append(
                f"| {r['run']} | {'yes' if field_run else 'replay'} | {lighting} | "
                f"{m.get('n', 0)} | {_fmt(value)} | {_fmt(target)} | {meets} | "
                f"{_fmt(off)} | {_fmt(gap)} | "
                f"{timing.get('detected_segments', 0)}/"
                f"{timing.get('drowsy_segments', 0)} | "
                f"{_fmt(timing.get('mean_detection_delay_s'), 1)} | "
                f"{_fmt(timing.get('false_alert_s'), 1)} |"
            )
            if field_run and gap is not None:
                direction = "below" if gap < 0 else "above"
                verdict = "met" if meets == "yes" else "NOT met"
                findings.append(
                    f"Run {r['run']} ({lighting}): field {target_metric} "
                    f"{value:.3f} is {abs(gap):.3f} {direction} the offline test value "
                    f"{off:.3f}; target {_fmt(target)} {verdict}."
                )
    else:
        lines.append("No run with ground truth (a fresh-subject protocol run) yet.")

    if not any(r.get("tag") == "fresh_subject" for r in field_runs):
        findings.append(
            "No fresh-subject field test has been run on a live camera, so the Phase 8 "
            "targets have not been checked in the field."
        )
    for tag, (description, _) in REQUIRED_TESTS.items():
        if tag != "fresh_subject" and not any(r.get("tag") == tag for r in field_runs):
            findings.append(f"{description}: not run yet (`--tag {tag}`).")
    if not device_ok:
        findings.append(
            "No live-camera run of 10 minutes or more with a clean stop yet "
            "(Phase 11 device test)."
        )
    lines += ["", "## Findings", ""] + [f"- {f}" for f in findings or ["None."]]
    return "\n".join(lines) + "\n"
