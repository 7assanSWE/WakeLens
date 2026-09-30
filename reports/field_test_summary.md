# Field test summary

Generated 2026-09-30 16:22 from 1 logged run(s) (0 on a live camera, 1 replayed). Replayed runs feed recorded frames instead of a camera; they exercise the software but are **not field tests** and never count below.

## Coverage

| Test | Required | Qualifying runs | Status |
| --- | --- | --- | --- |
| Phase 11 device run | >= 10 min on a live camera, clean stop | 0 | NOT RUN YET |
| Fresh subject through the scripted protocol | tag `fresh_subject` | 0 | NOT RUN YET |
| Day-to-night lighting transition | tag `day_night_transition` | 0 | NOT RUN YET |
| Multi-hour continuous run | tag `long_run`, >= 2 h | 0 | NOT RUN YET |

## Runs

| Run | Test | Source | Subject | Lighting | Minutes | Frames | FPS | Latency mean / p95 (ms) | Calibration | Alerts | Stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20260930-161025 | soak_replay | replay:glasses_nonsleepyCombination+glasses_sleepyCombination | - | day | 10.0 | 35282 | 58.8 | 17.0 / 39.9 | 1/2 accepted | 25 changes | duration reached |

## Latency by stage (mean / p95 ms)

| Run | Capture | Landmarks | Features | Classify | Alert |
| --- | --- | --- | --- | --- | --- |
| 20260930-161025 | 2.7 / 16.0 | 13.8 / 27.7 | 0.4 / 0.9 | 0.0 / 0.0 | 0.0 / 0.0 |

## Accuracy against the Phase 8 targets (accuracy)

No run with ground truth (a fresh-subject protocol run) yet.

## Findings

- No fresh-subject field test has been run on a live camera, so the Phase 8 targets have not been checked in the field.
- Day-to-night lighting transition: not run yet (`--tag day_night_transition`).
- Multi-hour continuous run: not run yet (`--tag long_run`).
- No live-camera run of 10 minutes or more with a clean stop yet (Phase 11 device test).
