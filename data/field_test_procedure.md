# Field Test Procedure (Phase 12)

The tests a validation-set number cannot replace. All of them run the real detector
(`run_device.py` / `run_field_test.py`) on a live camera, log every frame to
`reports/device/<timestamp>/`, and are summarized with:

```bash
uv run python scripts/summarize_field_tests.py
```

which writes `reports/field_test_summary.md`: what was run, what was observed, whether the Phase 8
targets were met, and the gap to the offline results, stated plainly. Replayed runs (`--replay`)
exercise the software but never count as field tests.

Consent and privacy rules from [collection_protocol.md](collection_protocol.md) apply to every
subject. **Never test in a moving vehicle**: sit in a parked car or at a desk set up as a driving
seat.

## Before any test

- `uv run python scripts/run_export.py` then `uv run python scripts/run_quantize_check.py`:
  the device refuses a model whose quantization check did not pass.
- Camera mounted as in the collection protocol; check the preview.
- On the Jetson, add `--gpio` and check the warning/alarm outputs (`deploy.gpio` pins) light and
  buzz before starting.

## 1. Phase 11 device run (>= 10 minutes)

The board runs continuously for at least 10 minutes against a live camera without crashing,
with sustained FPS and per-stage latency logged, and raises the alarm when the eyes are held closed.

```bash
uv run python scripts/run_device.py --duration-s 900 --tag device_check --condition lighting=day
```

During the run, hold your eyes closed for 3 s at least twice: the banner (and GPIO alarm pin)
must turn red within `deploy.alert.eyes_closed_alarm_s` (2 s). Note in the lab log whether it did.

## 2. Fresh-subject test

A subject who is in **no** training/validation/test split (the script checks
`data/splits/*_split.json` and refuses otherwise), through live calibration and the scripted
alert/drowsy protocol. Every prediction and alert is logged against the protocol segment.

```bash
uv run python scripts/run_field_test.py --subject S07 --condition lighting=day
```

Read the prompts to the subject as in the collection protocol. Repeat at night
(`--condition lighting=night`) for the night target. The summary reports window accuracy against
the Phase 8 target for that lighting, detection delay per drowsy segment, and false-alert time
during alert segments.

## 3. Day-to-night transition

One continuous run while the light changes: start in daylight (or room light) and dim it to night
conditions over ~10 minutes, then stay dark for 10 more. Watch for recalibration needs, face loss,
and false alerts as the image darkens.

```bash
uv run python scripts/run_device.py --duration-s 1500 --tag day_night_transition --condition lighting=transition
```

Note the times of lighting changes in the lab log.

## 4. Multi-hour continuous run (>= 2 hours)

Stability, memory, and thermal behaviour over time (on the Jetson: watch temperature and
throttling with `tegrastats` in another terminal).

```bash
uv run python scripts/run_device.py --duration-s 7200 --tag long_run --condition lighting=day --no-sound
```

A person should sit in front of the camera for at least part of it; an empty seat tests only
face-loss handling.

## Lab log (per run)

Date, run folder name, operator, subject ID, hardware (laptop / Jetson model), lighting, anything
unusual (subject laughed, left the seat, lights changed at mm:ss). Keep it next to the run folder
or in a team sheet; the summary cites run folder names.
