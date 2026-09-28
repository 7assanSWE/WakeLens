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

Tests that need the face-landmark model are skipped until it is downloaded (see below).

## Usage

**1. Download the face-landmark model** (MediaPipe FaceLandmarker, ~4 MB, checksum-verified,
saved to `data/models/`):

```bash
uv run python scripts/download_models.py
```

**2. Extract landmarks from a video** (Phase 1):

```bash
uv run python scripts/run_extract.py path/to/video.avi --dataset nthu_ddd --subject 001 --session night_sleepy
```

Writes `data/processed/<dataset>/<subject>/<session>.parquet` (one row per frame where a face was
detected; frames without a face are dropped, not interpolated) and a `<session>.meta.json` with
the detection-failure rate. `--session` defaults to the video's file name; `--fps` overrides a
missing or wrong container frame rate; existing output is only replaced with `--overwrite`.

## Layout

| Path | Contents |
| --- | --- |
| `src/drowsiness/` | The library: `landmarks`, `features`, `calibration`, `windowing`, `datasets`, `models`, `evaluation`, `embedded`, `deploy` |
| `configs/default.yaml` | Every path, threshold, and hyperparameter — nothing is hardcoded in code |
| `scripts/` | One CLI entry point per phase |
| `tests/` | Mirrors `src/drowsiness/` |
| `data/` | `raw/`, `processed/`, `models/`, `exported/` are local-only; `splits/` is committed |
| `reports/` | Generated metrics, tables, and plots |
