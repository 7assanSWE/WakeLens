"""Map measured results onto the ICS constraints and specifications.

Every verdict is one of ``PASS``, ``FAIL``, ``INSUFFICIENT EVIDENCE`` or
``NOT MEASURED``, and always comes with the evidence it rests on. A spec is
never reported as met without data: accuracy rests on held-out people (out
of fold or holdout), and a PASS whose confidence interval still reaches
below the target, or that rests on fewer than ``min_subjects`` people, is
reported as ``INSUFFICIENT EVIDENCE`` instead.

Specifications covered (numbering of the ICS specification sheet):

- Spec 6: >= 75% fatigue detection accuracy, normal (day) conditions;
- Spec 5: >= 70% accuracy, low-light / night conditions;
- Spec 7: session calibration completes within 30 s of trip start;
- Spec 1: >= 15 fps video processing; Spec 2: <= 67 ms per frame
  (from a device run's ``summary.json``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

PASS = "PASS"
FAIL = "FAIL"
INSUFFICIENT = "INSUFFICIENT EVIDENCE"
NOT_MEASURED = "NOT MEASURED"


@dataclass(frozen=True)
class SpecResult:
    """One row of the compliance table."""

    spec: str
    requirement: str
    verdict: str
    measured: str
    evidence: str


def _fmt(value: Any, digits: int = 3) -> str:  # noqa: ANN401
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def accuracy_spec(
    spec: str,
    condition: str,
    target: float,
    table: pd.DataFrame | None,
    *,
    source: str,
    min_subjects: int,
) -> SpecResult:
    """Verdict for an accuracy-per-condition spec from a condition report.

    Args:
        spec: e.g. ``"Spec 6"``.
        condition: ``lighting`` value, e.g. ``"day"``.
        target: Required accuracy.
        table: A ``conditions_lighting.csv`` table, or None if missing.
        source: Where the table came from (shown as evidence).
        min_subjects: Fewer held-out people than this cannot support a PASS.
    """
    requirement = f"accuracy >= {target:.2f} ({condition})"
    if table is None or table.empty or condition not in set(table["condition"]):
        return SpecResult(
            spec,
            requirement,
            NOT_MEASURED,
            "-",
            f"no {condition} windows in {source}",
        )
    row = table[table["condition"] == condition].iloc[0]
    accuracy, low, high = row["accuracy"], row["accuracy_lo"], row["accuracy_hi"]
    subjects = int(row["subjects"])
    measured = (
        f"{_fmt(accuracy)} (95% CI {_fmt(low)}-{_fmt(high)}), "
        f"{subjects} subjects, {int(row['n'])} windows"
    )
    evidence = (
        f"{source}; recall {_fmt(row['recall'])}, specificity "
        f"{_fmt(row['specificity'])}, balanced accuracy "
        f"{_fmt(row['balanced_accuracy'])}, drowsy rate {_fmt(row['drowsy_rate'])}"
    )
    if np.isnan(accuracy):
        verdict = NOT_MEASURED
    elif accuracy < target:
        verdict = FAIL
    elif subjects < min_subjects or np.isnan(low) or low < target:
        verdict = INSUFFICIENT
        evidence += (
            f"; point estimate meets the target but the interval or the "
            f"subject count (< {min_subjects}) does not support the claim"
        )
    else:
        verdict = PASS
    return SpecResult(spec, requirement, verdict, measured, evidence)


def calibration_spec(
    windows_meta: dict[str, Any] | None,
    device: dict[str, Any] | None,
    *,
    limit_s: float,
    duration_s: float,
) -> SpecResult:
    """Spec 7: calibration within ``limit_s`` of trip start.

    Offline, a session's calibration ends at its enrollment slice's start
    plus ``duration_s``; it complies when that is within ``limit_s`` and the
    calibration was accepted. On a device run, each rejected attempt adds
    another ``duration_s``.
    """
    requirement = f"calibration complete <= {limit_s:.0f} s from trip start"
    parts, verdict = [], NOT_MEASURED
    if windows_meta:
        sessions = _meta_sessions(windows_meta)
        if sessions:
            ends = [
                float(s.get("calibration_start_s", 0.0)) + duration_s for s in sessions
            ]
            accepted = [
                bool(s.get("calibration", {}).get("is_acceptable")) for s in sessions
            ]
            ok = sum(a and e <= limit_s for a, e in zip(accepted, ends, strict=True))
            parts.append(
                f"dataset: {ok}/{len(sessions)} sessions calibrated within "
                f"{limit_s:.0f} s ({sum(accepted)} accepted at all)"
            )
            verdict = PASS if ok == len(sessions) else FAIL
    if device and device.get("calibrations"):
        attempts = device["calibrations"]
        first_ok = next(
            (i for i, c in enumerate(attempts) if c.get("is_acceptable")), None
        )
        took = None if first_ok is None else (first_ok + 1) * duration_s
        parts.append(
            f"device run: {len(attempts)} attempt(s), "
            + ("never accepted" if took is None else f"accepted after {took:.0f} s")
        )
        device_ok = took is not None and took <= limit_s
        verdict = (
            (PASS if device_ok else FAIL)
            if verdict == NOT_MEASURED
            else (verdict if device_ok else FAIL)
        )
    return SpecResult(
        "Spec 7",
        requirement,
        verdict,
        f"configured duration {duration_s:.0f} s",
        "; ".join(parts) or "no windows.meta.json or device run",
    )


def _meta_sessions(meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Session entries of a windows.meta.json (pooled ones nest per source)."""
    if "sessions" in meta:
        return list(meta["sessions"].values())
    out = []
    for source in meta.get("sources", {}).values():
        out += list(source.get("sessions", {}).values())
    return out


def device_specs(
    device: dict[str, Any] | None, *, min_fps: float, max_frame_ms: float
) -> list[SpecResult]:
    """Spec 1 (fps) and Spec 2 (per-frame latency) from a device summary."""
    if not device:
        return [
            SpecResult("Spec 1", f">= {min_fps:.0f} fps", NOT_MEASURED, "-", "no run"),
            SpecResult(
                "Spec 2", f"<= {max_frame_ms:.0f} ms/frame", NOT_MEASURED, "-", "no run"
            ),
        ]
    origin = (
        f"device run {device.get('_run', '?')} (source {device.get('source', '?')}; "
        "confirm it ran on the target board)"
    )
    fps = float(device.get("sustained_fps", float("nan")))
    total = device.get("latency", {}).get("total", {})
    mean_ms, p95_ms = total.get("mean_ms"), total.get("p95_ms")
    return [
        SpecResult(
            "Spec 1",
            f">= {min_fps:.0f} fps sustained",
            NOT_MEASURED if np.isnan(fps) else (PASS if fps >= min_fps else FAIL),
            f"{_fmt(fps, 1)} fps over {_fmt(device.get('duration_s'), 0)} s",
            origin,
        ),
        SpecResult(
            "Spec 2",
            f"<= {max_frame_ms:.0f} ms per frame (95th percentile)",
            (
                NOT_MEASURED
                if p95_ms is None
                else (PASS if p95_ms <= max_frame_ms else FAIL)
            ),
            f"mean {_fmt(mean_ms, 1)} ms, p95 {_fmt(p95_ms, 1)} ms",
            origin,
        ),
    ]


def render_markdown(title: str, results: list[SpecResult], notes: list[str]) -> str:
    """The compliance report as Markdown."""
    lines = [
        f"# {title}",
        "",
        "| Spec | Requirement | Verdict | Measured | Evidence |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in results:
        lines.append(
            f"| {r.spec} | {r.requirement} | **{r.verdict}** | {r.measured} | "
            f"{r.evidence} |"
        )
    if notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    return "\n".join(lines) + "\n"
