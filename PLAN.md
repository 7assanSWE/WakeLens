# Driver Drowsiness Detector — Implementation Plan for Claude Code

This is a phase-by-phase build plan for the AI component described in the project's design plan
(datasets, features, model, stack, hardware — see that doc for the *why*; this file is the *how*,
written to be handed directly to Claude Code as a working brief).

**How to use this with Claude Code:** paste or attach this whole file at the start of a session (or
save it as `PLAN.md` in the repo root and say "work through PLAN.md phase by phase"). Work one phase
at a time — each phase ends with a **Definition of Done**; stop there, show the results, and wait for
a go-ahead before starting the next phase. Do not skip ahead to later phases even if it seems faster.

---

## Global conventions (apply to every phase)

- **Language/runtime:** Python 3.11.
- **Package management:** `pyproject.toml` + `uv` or `pip` + `requirements.txt` (either is fine —
  pick one in Phase 0 and stay consistent).
- **Style:** type hints on every function signature, docstrings on every public function, formatted
  with `black`, linted with `ruff`.
- **Testing:** `pytest`. Every module in `src/drowsiness/` gets a matching test file in `tests/`.
  No phase is done until its tests pass.
- **No hardcoded paths.** All paths, thresholds, and hyperparameters live in `configs/default.yaml`,
  loaded once at the top of each script.
- **No silent failures.** A missing landmark, an empty window, a corrupt frame — raise or log
  explicitly, never pass silently as a zero or a default.
- **Commit after each phase**, not after each file. Commit message = the phase name and a one-line
  summary of what was verified.
- **Determinism:** set and log a random seed everywhere a split or a model is initialized.

## Repository structure (create in Phase 0, fill in as phases proceed)

```
drowsiness-detector/
├── README.md
├── PLAN.md                      # this file
├── pyproject.toml
├── configs/
│   └── default.yaml
├── data/
│   ├── raw/                     # downloaded datasets (gitignored)
│   ├── processed/                # extracted feature tables (gitignored)
│   └── splits/                  # subject → split assignment files (committed, small)
├── src/
│   └── drowsiness/
│       ├── __init__.py
│       ├── landmarks/           # MediaPipe wrapper
│       ├── features/            # EAR, PERCLOS, duration, MAR, head pose
│       ├── calibration/         # baseline calibration + normalization
│       ├── windowing/           # sliding window + temporal aggregation
│       ├── datasets/            # dataset loaders + subject-independent splitting
│       ├── models/              # baseline ladder, RF/XGBoost, optional NN
│       ├── evaluation/          # metrics, day/night eval, reporting
│       ├── embedded/            # quantization / export
│       └── deploy/              # on-device inference + alert logic
├── scripts/                     # one CLI entry point per phase (run_extract.py, run_train.py, …)
├── notebooks/                   # exploration only — no logic lives here permanently
├── tests/                       # mirrors src/drowsiness/
└── reports/                     # generated metrics, plots, confusion matrices
```

---

## Phase 0 — Repo scaffolding and environment

**Objective:** a working, empty skeleton that installs cleanly and runs a smoke test.

**Tasks**
- Create the repository structure above.
- `pyproject.toml` with dependencies: `opencv-python`, `mediapipe`, `numpy`, `pandas`, `scikit-learn`,
  `xgboost`, `pyyaml`, `pytest`, `black`, `ruff`. Pin versions.
- `configs/default.yaml` with placeholder keys for: dataset paths, window length/step, calibration
  duration, EAR/MAR thresholds, model hyperparameters, random seed.
- `README.md`: one paragraph on what the project is, how to install, how to run the test suite.
- A `tests/test_smoke.py` that just imports every package under `src/drowsiness/` and asserts no
  import errors.

**Definition of Done:** `pip install -e .` (or `uv sync`) succeeds from a clean environment;
`pytest` runs and passes (even with near-empty modules); `black --check .` and `ruff check .` pass.

---

## Phase 1 — Landmark extraction

**Objective:** turn a video file or camera stream into a per-frame landmark stream.

**Tasks**
- `src/drowsiness/landmarks/extractor.py`: a `LandmarkExtractor` class wrapping MediaPipe FaceMesh.
  - `extract_frame(frame: np.ndarray) -> FrameLandmarks | None` — returns `None` on detection
    failure (do not fabricate a zero-landmark result).
  - `FrameLandmarks` dataclass: timestamp, the eye/mouth landmark subset needed downstream, a
    detection-confidence field.
- `scripts/run_extract.py`: CLI that takes a video path, runs the extractor frame by frame, and
  writes a per-frame landmark table (Parquet or CSV) to `data/processed/<dataset>/<subject>/<session>.parquet`.
- Handle detection failure explicitly: log the failure rate per video; do not interpolate landmarks
  silently at this stage (that decision belongs to Phase 3/4, not here).

**Definition of Done:** running `scripts/run_extract.py` on one sample video from NTHU-DDD produces
a landmark table with one row per successfully-detected frame, a logged detection-failure rate, and
a unit test that feeds the extractor a synthetic all-black frame and asserts it returns `None`
rather than crashing.

---

## Phase 2 — Feature engineering

**Objective:** compute EAR, PERCLOS, closure duration, MAR, head pose, and blink rate from a
landmark table — as pure, deterministic functions with unit tests, independent of any dataset or
video I/O.

**Tasks**
- `src/drowsiness/features/geometry.py`: `ear(landmarks) -> float`, `mar(landmarks) -> float`,
  `head_pose(landmarks) -> tuple[float, float, float]` (yaw, pitch, roll). Pure functions, no
  side effects, fully unit-testable with hand-constructed landmark fixtures.
- `src/drowsiness/features/temporal.py`: given a per-frame EAR/MAR/head-pose stream and a
  closed-eye threshold, compute `perclos(window) -> float`, `closure_duration(stream) -> float`
  (running duration tracker), `blink_rate(stream) -> float`.
- Explicit missing-landmark policy: a documented function `handle_gap(stream, max_gap_frames)` that
  holds the last valid reading for short gaps and marks a session-level "low confidence" flag past
  `max_gap_frames` (configurable). Write a test proving eyes-closed and face-not-detected produce
  *different* downstream states.
- `scripts/run_features.py`: CLI that reads a landmark table (Phase 1 output) and writes a per-frame
  feature table.

**Definition of Done:** every function in `geometry.py` and `temporal.py` has at least one unit test
with a hand-constructed input and a hand-checked expected output (not just "runs without error").
The missing-landmark test above passes.

---

## Phase 3 — Calibration and normalization

**Objective:** the 30-second per-driver baseline, ratio normalization, and calibration
acceptance checks — as an isolated, testable module.

**Tasks**
- `src/drowsiness/calibration/baseline.py`:
  - `compute_baseline(ear_stream, mar_stream) -> CalibrationResult` — median EAR and median MAR
    over the calibration window.
  - `CalibrationResult` includes the medians, the number of valid frames used, and an
    `is_acceptable: bool` computed from: minimum valid-frame fraction, and EAR spread (IQR) within
    a configured bound.
  - `normalize(value, baseline) -> float` implementing `EAR_norm = EAR / baseline`.
- Reject-and-reprompt logic: `compute_baseline` must be able to signal "insufficient/unstable
  calibration" rather than always returning a usable result.
- Unit tests: a clean calibration stream → accepted; a stream with too many missing frames →
  rejected; a stream with a deliberately wide spread (simulated head movement) → rejected.

**Definition of Done:** `CalibrationResult.is_acceptable` correctly flags at least three
deliberately-broken synthetic calibration streams (too few frames, too much spread, all-missing)
as unacceptable, and one clean synthetic stream as acceptable — each as its own test case.

---

## Phase 4 — Temporal windowing

**Objective:** turn a continuous, calibrated feature stream into fixed-length, labeled windows —
the actual training samples.

**Tasks**
- `src/drowsiness/windowing/windows.py`: `make_windows(feature_stream, window_s, step_s) ->
  list[Window]`. A `Window` carries: the raw per-frame feature slice, its computed summary
  statistics (mean/std/min/max of EAR/MAR, PERCLOS, max closure duration, blink rate, head-pose
  mean/variance), its subject ID, session ID, and condition tags (day/night, glasses, etc.).
- Window length and step size read from `configs/default.yaml`, not hardcoded — this is a
  hyperparameter to be swept later (Phase 6), not fixed here.
- Session-boundary handling: windows never span two different recordings/sessions.
- `scripts/run_windows.py`: CLI that reads a feature table and a label file, and writes a windowed,
  labeled feature table to `data/processed/<dataset>/windows.parquet`.

**Definition of Done:** a synthetic 60-second feature stream at a known frame rate produces the
exact expected number of windows for a given window/step configuration (a unit test with a hand-
computed expected count), and no window's frames cross a session boundary in a test with two
concatenated synthetic sessions.

---

## Phase 5 — Subject-independent splitting

**Objective:** the single most important correctness gate in the whole project — get this wrong and
every later number is suspect.

**Tasks**
- `src/drowsiness/datasets/split.py`: `subject_independent_split(subject_ids, ratios, seed) ->
  SplitAssignment` mapping each subject to train/val/test.
- `assert_no_leakage(windows_df, split_assignment)` — a hard check callable from any later script,
  raising if any subject appears in more than one split.
- Persist the split assignment to `data/splits/<dataset>_split.json` and **never regenerate it**
  once training has started against it (load-if-exists, else create).
- Unit test: construct a synthetic windowed table with known subjects, split it, assert (a) every
  subject appears in exactly one split, (b) `assert_no_leakage` raises when given a deliberately
  corrupted assignment with one subject in two splits.

**Definition of Done:** `assert_no_leakage` is wired into `scripts/run_train.py` (Phase 6) as a
mandatory pre-training check that aborts training if it fails.

---

## Phase 6 — Baseline ladder and model training

**Objective:** implement every rung of the baseline ladder from the design plan, under one shared
evaluation harness, so every model is compared fairly.

**Tasks**
- `src/drowsiness/models/baselines.py`: majority-class predictor, single-EAR-threshold predictor,
  hand-tuned rule (EAR+PERCLOS+duration+MAR+head-pose) predictor — each implementing a common
  `predict(window) -> float` (probability-like score) interface.
- `src/drowsiness/models/classical.py`: thin wrappers around `LogisticRegression`,
  `RandomForestClassifier`, and `XGBClassifier`/`LGBMClassifier`, all trained on the summary-
  statistic feature vector from Phase 4, all implementing the same interface as the baselines.
- `src/drowsiness/evaluation/metrics.py`: confusion matrix, accuracy, precision, recall,
  specificity, F1, FPR, FNR, ROC-AUC, PR-AUC — computed from predictions + labels, with a
  `full_report(y_true, y_score, threshold) -> dict` convenience function.
- `scripts/run_train.py`: CLI that loads the windowed table, the split assignment, trains every
  rung of the ladder on the training set, evaluates every rung on the validation set with
  `full_report`, and writes a comparison table to `reports/baseline_comparison.csv`.
- Hyperparameter search (Random Forest depth/tree-count, regularization strength for Logistic
  Regression) against the validation set only — wire this in as a config-driven grid, not
  hardcoded values.

**Definition of Done:** `reports/baseline_comparison.csv` exists with one row per ladder rung and
columns for every metric in `metrics.py`, on a real (even if small) dataset run end to end from
Phase 1 through here. Subject-independent split (Phase 5) is confirmed active for this run.

---

## Phase 7 — Optional: temporal neural network comparison

**Objective:** only start this phase after Phase 6 produces a working comparison table. Its purpose
is to test whether a learned temporal model beats the tree-ensemble baseline — it is not the
default deployment target.

**Tasks**
- `src/drowsiness/models/temporal_nn.py`: a small 1D-CNN or GRU (TensorFlow/Keras) operating on
  the per-window raw feature sequence (not the summary statistics).
- Train and evaluate it through the exact same `full_report` harness and the exact same
  subject-independent split as Phase 6, so the comparison is apples-to-apples.
- Append its row to `reports/baseline_comparison.csv`.

**Definition of Done:** the temporal model's row is in the same comparison table as every classical
baseline. Do **not** promote it to the deployed model unless it beats the best classical model by a
margin you can point to in that table — record the decision either way in `reports/model_decision.md`.

---

## Phase 8 — Day/night evaluation

**Objective:** the two headline targets (≥75% day, ≥70% night) evaluated correctly and separately.

**Tasks**
- `src/drowsiness/evaluation/conditions.py`: `evaluate_by_condition(model, windows_df, condition_col)
  -> dict[str, dict]` — runs `full_report` once per condition value (day/night, and later
  glasses/no-glasses, etc.).
- Confound check: a function that reports subject overlap and class-balance per condition subset,
  so a day/night gap can't silently be a subject-mix or base-rate artifact instead.
- `scripts/run_eval_conditions.py`: CLI producing `reports/day_night_report.csv` for the chosen
  final model from Phase 6/7.

**Definition of Done:** `reports/day_night_report.csv` has separate rows for day and night with the
full metric suite, plus a confound-check summary confirming subject overlap and class balance
across the two.

---

## Phase 9 — Own data collection tooling

**Objective:** the scripts needed to record and label your own subjects on your own hardware —
built now so data collection can start in parallel with later phases.

**Tasks**
- `scripts/record_session.py`: captures camera frames + timestamps to disk for a labeled session
  (subject ID, condition tags entered at start), runs the Phase 3 calibration live at the start of
  each session and logs whether it was accepted.
- `scripts/label_session.py`: a minimal CLI or simple viewer for assigning window-level labels to a
  recorded session (manual review, or import from a scripted protocol's timing).
- A `data/collection_protocol.md` describing exactly what to tell each subject, what conditions to
  cover, and what metadata to record per session — written now so it's consistent across every
  session collected later.

**Definition of Done:** one full dry-run session recorded, calibrated, and labeled end to end by a
team member, producing a file that Phase 1's extractor can read without modification.

---

## Phase 10 — Embedded export and quantization

**Objective:** convert the Phase 6/7 winning model into a form that runs on the target board.

**Tasks**
- `src/drowsiness/embedded/export.py`: export the classical model (treelite or a hand-rolled
  minimal inference function, since scikit-learn/XGBoost models don't need TFLite) or the NN
  model (Keras → TFLite, INT8 post-training quantization) into `data/exported/`.
- `scripts/run_quantize_check.py`: re-runs `full_report` using the *exported/quantized* model on
  the validation set and diffs it against the pre-export numbers from Phase 6 — must be run before
  accepting a quantized model.

**Definition of Done:** `reports/quantization_check.csv` shows pre- and post-export metrics side by
side, with the accuracy delta explicitly called out. A drop beyond a stated tolerance blocks moving
to Phase 11 until addressed.

---

## Phase 11 — On-device inference and alert logic

**Objective:** the actual embedded pipeline — camera in, alert out — on the target hardware.

**Tasks**
- `src/drowsiness/deploy/pipeline.py`: the real-time loop — capture frame → landmarks (Phase 1) →
  features (Phase 2) → normalize against the session's calibration (Phase 3) → window buffer
  (Phase 4) → classify (Phase 10's exported model) → alert decision.
- `src/drowsiness/deploy/alert.py`: deterministic hysteresis/escalation logic (e.g. "require N
  consecutive drowsy windows before the first alert; escalate from vibration to sound + LED after
  continued drowsiness") driving GPIO output — never wired directly to a single raw model output.
- `scripts/run_device.py`: the entry point that runs on the Raspberry Pi.
- Per-stage latency logging (capture / landmarks / features / classify / alert) written to a log
  file for profiling.

**Definition of Done:** `scripts/run_device.py` runs continuously on the target board against a live
camera for at least 10 minutes without crashing, logs sustained FPS and per-stage latency, and
triggers a visible/audible alert when eyes are deliberately held closed past the configured
duration.

---

## Phase 12 — System-level and real-world testing

**Objective:** the tests that a validation-set number cannot substitute for.

**Tasks**
- A fresh-subject test script: run a subject who was in none of the training/validation/test splits
  through live calibration and a scripted alert/no-alert drive, logging every prediction and alert.
- A day-to-night transition test and a multi-hour continuous-run test, both using
  `run_device.py`'s existing logging.
- `scripts/summarize_field_tests.py`: aggregates the logs above into `reports/field_test_summary.md`.

**Definition of Done:** `reports/field_test_summary.md` exists and states, per test, what was run,
what was observed, and whether it met the Phase 8 targets — including any gap between offline and
field results, stated plainly rather than smoothed over.

---

## Phase 13 — Documentation for the report

**Objective:** package what was built and measured into report-ready material — the last phase,
not an ongoing side task.

**Tasks**
- `reports/methodology.md`: pulls together the design decisions from each phase (feature set,
  window length chosen and why, model chosen and why, split protocol) into one narrative.
- Export the key tables/figures already produced (`baseline_comparison.csv`,
  `day_night_report.csv`, `quantization_check.csv`, `field_test_summary.md`) into a single
  `reports/results_summary.md`.

**Definition of Done:** `reports/results_summary.md` alone is enough for a teammate who wasn't
involved in the build to understand what was built, how it was evaluated, and what the numbers were
— without needing to read the code.

---

## Quick phase map

| Phase | Deliverable |
| --- | --- |
| 0 | Working repo skeleton |
| 1 | Landmark extraction from video |
| 2 | EAR / PERCLOS / duration / MAR / head-pose feature functions |
| 3 | Calibration + normalization + acceptance checks |
| 4 | Temporal windowing |
| 5 | Subject-independent splitting + leakage guard |
| 6 | Baseline ladder + classical model comparison table |
| 7 | Optional temporal NN comparison |
| 8 | Day/night evaluation |
| 9 | Own-data recording + labeling tools |
| 10 | Embedded export + quantization check |
| 11 | On-device real-time inference + alert logic |
| 12 | Field tests (fresh subject, day/night transition, long run) |
| 13 | Report documentation |
