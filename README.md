# Driver Drowsiness Detector

A camera-based driver drowsiness detector built for embedded deployment (Raspberry Pi). It
extracts face landmarks with MediaPipe, computes eye/mouth/head-pose features (EAR, PERCLOS,
closure duration, MAR, head pose, blink rate), normalizes them against a short per-driver
calibration, aggregates them over sliding time windows, and classifies each window as alert or
drowsy using a ladder of baselines and classical models evaluated under a strict
subject-independent split. The build is organized in phases — see [PLAN.md](PLAN.md).

## Install

Requires [uv](https://docs.astral.sh/uv/) (`pip install uv`). uv uses Python 3.11 and fetches
it automatically if it is not installed.

```bash
uv sync
```

This creates `.venv/`, installs the `drowsiness` package in editable mode, and installs the dev
tools (pytest, black, ruff).

**Troubleshooting (Windows)**

- `uv` not found after `pip install uv`: run it as `python -m uv ...` instead.
- `uv sync` fails with *"Missing expected target directory for Python minor version link"*:
  create the venv from a specific 3.11 interpreter, then sync again:
  `uv venv --python <path-to-python3.11.exe>` followed by `uv sync`.

## Run the tests and checks

```bash
uv run pytest
uv run black --check .
uv run ruff check .
```

## Layout

| Path | Contents |
| --- | --- |
| `src/drowsiness/` | The library: `landmarks`, `features`, `calibration`, `windowing`, `datasets`, `models`, `evaluation`, `embedded`, `deploy` |
| `configs/default.yaml` | Every path, threshold, and hyperparameter — nothing is hardcoded in code |
| `scripts/` | One CLI entry point per phase |
| `tests/` | Mirrors `src/drowsiness/` |
| `data/` | `raw/`, `processed/`, `models/`, `exported/` are local-only; `splits/` is committed |
| `reports/` | Generated metrics, tables, and plots |
