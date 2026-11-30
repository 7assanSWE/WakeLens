# Driver Drowsiness Detector

## Quick start: run the detector on your laptop camera

You need only [uv](https://docs.astral.sh/uv/getting-started/installation/) and a webcam: the
models trained on NTHU-DDD are already in the repository (`data/exported/nthu_ddd/`), so no
dataset or training is needed. uv installs Python 3.11 and every package itself.

```bash
git clone https://github.com/7assanSWE/WakeLens.git
cd WakeLens
uv sync                                      # once: creates .venv/ and installs everything
uv run python scripts/download_models.py     # once: the MediaPipe face model (~4 MB)
uv run python scripts/check_device.py        # every line should say OK
uv run python scripts/live_monitor.py        # the detector, showing everything it measures
```

`uv sync` also installs PyTorch and the test tools; to only run the detector,
`uv sync --no-group train --no-group dev` is much smaller.

`live_monitor.py` draws the landmarks on your face and prints a line twice a second with EAR,
PERCLOS, eye-closure time, MAR, yaw/pitch/roll, the drowsiness score and the alert level.
`run_device.py` is the same detector without the extra metrics (and with logging and GPIO for the
Jetson). Keys: `q` quit, `c` recalibrate; `--print-every-s 1` prints less often, `--no-sound`
mutes, `--camera 1` picks another camera.

Look straight ahead with eyes open for the first 15 s (calibration), then use it normally: the
banner turns orange (mild, WARNING) when your eyes stay closed 0.8 s, and red (severe, ALARM) at
2 s or when a second 0.8 s closure comes within 30 s. It stops once your eyes are open again.

| Download | Needed for | How |
| --- | --- | --- |
| uv | everything | [install guide](https://docs.astral.sh/uv/getting-started/installation/) |
| Face model `data/models/face_landmarker.task` | everything | `scripts/download_models.py` |
| NTHU-DDD dataset (~2.4 GB unzipped) | retraining and evaluation only | see [NTHU-DDD](#nthu-ddd-retraining-from-the-dataset) |

---

A camera-based driver drowsiness detector built for embedded deployment (NVIDIA Jetson). It
extracts face landmarks with MediaPipe, computes eye/mouth/head-pose features (EAR, PERCLOS,
closure duration, MAR, head pose, blink rate), normalizes them against a short per-driver
calibration, aggregates them over sliding time windows, and classifies each window as alert or
drowsy using a ladder of baselines and classical models evaluated under a strict
subject-independent split. The build is organized in phases — see [PLAN.md](PLAN.md).

## Install

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) (or `pip install uv`).
uv uses Python 3.11 and fetches it automatically if it is not installed.

```bash
uv sync
```

This creates `.venv/`, installs the `drowsiness` package in editable mode, the dev tools
(pytest, black, ruff) and PyTorch for training the temporal network (`train` group). A device
that only runs the detector can skip both: `uv sync --no-group train --no-group dev`.

**Troubleshooting (Windows)**

- `uv` not found after `pip install uv`: run it as `python -m uv ...` instead.
- Every `uv run` fails with *"No module named 'python'"* (typically after reinstalling uv): the
  uv cache is stale. Run `uv cache clean`, then `uv sync` again.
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

**3. Compute per-frame features** (Phase 2):

```bash
uv run python scripts/run_features.py data/processed/nthu_ddd/001/night_sleepy.parquet
```

Writes `<session>.features.parquet` next to the input: one row per decoded frame with EAR (per
eye and mean), MAR, head pose (yaw/pitch/roll in degrees), `eye_state` (`open` / `closed` /
`no_face`), and the running `closure_duration_s`. Missing-landmark policy: gaps of at most
`features.max_gap_frames` hold the last valid reading (`held=True`); longer gaps stay `NaN` →
`no_face` and mark the session `low_confidence` in `<session>.features.meta.json`. Face-not-detected
is never treated as eyes-closed.

**4. Build the windowed training table** (Phases 3–4):

```bash
uv run python scripts/run_windows.py --dataset nthu_ddd
```

For each session: calibrate on the first `calibration.duration_s` seconds (median EAR/MAR; rejected
calibrations skip the session and are listed in the report), normalize (`ear_norm = EAR / baseline`,
`mar_delta = MAR − baseline`), then cut `windowing.window_s`-long windows every `windowing.step_s`
seconds after the calibration period. Writes `data/processed/<dataset>/windows.parquet` (one row per
window: IDs, condition tags, summary statistics, label, `usable` flag) and `windows.meta.json`.

It needs two CSVs (paths from `datasets.<name>.labels_path` / `sessions_path`, or `--labels` /
`--sessions`):

| File | Columns | Meaning |
| --- | --- | --- |
| `labels.csv` | `subject_id, session_id, start_ms, end_ms, label` | Frames in `[start_ms, end_ms)` are drowsy (1) or alert (0); uncovered frames are unlabeled |
| `sessions.csv` | `subject_id, session_id, <tag>...` | Per-session condition tags such as `lighting` or `glasses` |

A window is labeled drowsy when at least `windowing.label_min_fraction` of its labeled frames are.

**5. Train and compare the model ladder** (Phases 5–6):

```bash
uv run python scripts/run_train.py --dataset nthu_ddd
```

On first run this assigns every subject to exactly one of train/val/test (seeded by `seed`,
ratios from `split.ratios`) and freezes the assignment in `data/splits/<dataset>_split.json`, which
is committed to git. Later runs only load it: a changed seed/ratios or unseen subjects raise
instead of silently re-splitting (delete the file by hand to re-split, then retrain everything).
Before any training, `assert_no_leakage` must pass or the run aborts.

It then trains every rung of the ladder on the training split and evaluates each on the
validation split with the same metrics and threshold (`evaluation.threshold`); the test split is
not touched:

| Rung | Model |
| --- | --- |
| 0 | Majority class (training drowsy rate; ROC-AUC 0.5 floor) |
| 1 | Single EAR threshold on `ear_norm_mean` (Youden-optimal on train) |
| 2 | Hand-tuned rule: weighted EAR / PERCLOS / closure / yawn / nod indicators (`models.hand_rule`) |
| 3–5 | Logistic regression, random forest, XGBoost, each grid-searched on validation (`models.<name>` grids, `models.selection_metric`) |

The learned models (rungs 3–5) read only the eye and mouth statistics (`LEARNED_FEATURES` in
`src/drowsiness/models/base.py`), not head pose. In NTHU-DDD the alert recordings are scripted with
talking and looking around while drowsy drivers keep their head still, and the camera sits about
24° to the side; with head pose, the model learned "still head = drowsy" and kept a still, attentive
driver in front of a webcam in ALARM. The rule baselines still use head pitch for nodding.

Outputs: `reports/<dataset>/baseline_comparison.csv` (one row per rung: accuracy, precision,
recall, specificity, F1, FPR, FNR, ROC-AUC, PR-AUC, confusion counts, seed, split file),
`reports/<dataset>/hparam_search.csv`, and fitted models in `data/models/<dataset>/`.

**6. Day/night evaluation** (Phase 8):

```bash
uv run python scripts/run_eval_conditions.py --dataset nthu_ddd
```

Evaluates the chosen model (default: the best validation rung in `baseline_comparison.csv`;
override with `--model`) on the **test** split, separately for each value of
`evaluation.condition_column` (`lighting` → day / night), and checks `evaluation.targets`
(accuracy ≥ 0.75 day, ≥ 0.70 night). Writes `reports/<dataset>/day_night_report.csv` (full metric
suite per condition, subjects, drowsy rate, target, `meets_target`) and `day_night_confounds.json`,
which lists the subjects in each condition, those shared by both, and the drowsy-rate gap, with
warnings when a day/night difference could be a subject-mix or base-rate effect instead of a
lighting effect.

### NTHU-DDD: retraining from the dataset

Only needed to retrain or re-evaluate; the trained exports are already committed. Download the
Kaggle frame archive [NTHU Dataset DDD Multi-Class](https://www.kaggle.com/datasets/samymesbah/nthu-dataset-ddd-multi-class)
(free Kaggle account) and unzip it into `data/raw/archive/`, so the frames are in
`data/raw/archive/Multi class/train/` (or point `datasets.nthu_ddd.frames_dir` in
`configs/default.yaml` elsewhere). The archive ships JPEG frames named
`{subject}_{scenario}_{behavior}_{frame}_{label}.jpg`, not videos. Then:

```bash
uv run python scripts/prepare_nthu_ddd.py          # index: frame lists, labels, sessions, calibration map
uv run python scripts/extract_dataset.py --workers 6  # Phases 1-2 for all 27 sessions (resumable)
uv run python scripts/run_windows.py --dataset nthu_ddd
uv run python scripts/run_train.py --dataset nthu_ddd
uv run python scripts/run_eval_conditions.py --dataset nthu_ddd --condition glasses
uv run python scripts/run_export.py --dataset nthu_ddd
uv run python scripts/run_quantize_check.py --dataset nthu_ddd
uv run python scripts/run_train_nn.py --dataset nthu_ddd   # optional: the temporal network
```

Each recording is rebuilt in frame order at 30 fps. Every session is calibrated on the same
subject and scenario's all-alert `nonsleepyCombination` recording, on its most stable 30-s window
(`calibration.reference_search_step_s`). The subset has 4 subjects and no night footage, so
results rest on one validation and one test subject.

### DROZY: night (lights-off) evaluation

DROZY supplies the night footage that the NTHU subset lacks: 14 subjects on near-infrared video,
test 1 rested with the lights on, tests 2-3 sleep-deprived with the lights off. Download
`DROZY.zip` (no registration) from [ORBi](https://orbi.uliege.be/handle/2268/191620) into
`data/raw/drozy_download/`. It is licensed for research use only: never commit its videos,
features or other derived data. The repo commits only the night model the device runs
(`data/exported/drozy/ear_threshold.npz`, a single EAR threshold); the data stays at the link above.
Then:

```bash
uv run python scripts/prepare_drozy.py             # index: videos, KSS labels, lighting, calibration map
uv run python scripts/extract_dataset.py --dataset drozy --workers 6
uv run python scripts/run_windows.py --dataset drozy
uv run python scripts/run_train.py --dataset drozy
uv run python scripts/run_eval_conditions.py --dataset drozy
```

A session is drowsy when its KSS rating is at least `datasets.drozy.kss_drowsy_at_least` (7).
Every session calibrates on the same subject's test 1. Results and limitations are in
`reports/drozy/night_evaluation.md`.

To train one model on both datasets (same people in each split as the single-dataset runs):

```bash
uv run python scripts/combine_datasets.py --datasets nthu_ddd drozy --output combined
uv run python scripts/run_train.py --dataset combined
uv run python scripts/run_eval_conditions.py --dataset combined --condition source_lighting
```

Findings: `reports/combined/combined_evaluation.md`. To compare that general model with a
brightness switch between the NTHU (day) and DROZY (night) models, run
`uv run python scripts/run_eval_switch.py`; findings in `reports/combined/day_night_approaches.md`.

### UTA-RLDD + original NTHU-DDD videos: retraining and measuring accuracy

The four-subject Kaggle subset cannot support the accuracy specifications: the reported 0.88
day accuracy rests on one test person, and night accuracy (Spec 5) cannot be measured at all.
This pipeline adds independent people and real night footage, and measures accuracy with
subject-grouped cross-validation and confidence intervals. **No accuracy figure exists for it
until you run it on the data**; the commands below have only been exercised on synthetic data
and tiny generated videos.

| Dataset key | What | Get it |
| --- | --- | --- |
| `uta_rldd` | UTA-RLDD: 60 people, natural fatigue, ~30 h, 5 official subject folds (111 GB) | [official site](https://sites.google.com/view/utarldd/home); unzip `Fold*_part*` into `data/raw/uta-rldd/videos/` |
| `nthu_video` | Original NTHU-DDD videos: day 30 fps and night 15 fps, glasses, per-frame labels | NTHU CV Lab license; place `<subject>/<scenario>/<behavior>.avi` (+ `*_drowsiness.txt`) under `data/raw/nthu-ddd-video/videos/` |
| `pooled_nthu_uta` | Both, pooled by `pool_windows.py` | - |

Subject IDs are dataset-qualified (`uta-01`, `nthuv-001`), and the Kaggle subset is never pooled
with the original videos, because they hold the same people. Each prepare script also writes a
`manifest.json` with the source, the license note and the file inventory (`--checksums` adds SHA-256). Never
commit or publish frames: only some UTA participants allowed their faces to be shown.

**On a server, one script does everything below**: `scripts/run_full_pipeline.sh`. The
dataset links, the Kaggle mirror fallback and the push target are at the top of the script.
It covers setup, download, prepare, extract, windows, train, experiments, export (including the
tuned threshold), and commit and push. Run it inside `tmux`:

```bash
bash scripts/run_full_pipeline.sh pilot   # optional: 3 subjects, 5 minutes each, to check first
bash scripts/run_full_pipeline.sh         # every stage; or name stages, e.g. "train experiments"
```

NTHU-DDD videos are only available under license, so the script cannot download them. Copy them
in by hand; without them it trains on UTA-RLDD alone. The steps the script runs are:

**1. Pilot first** (a few subjects, the first 5 minutes of each video). Check landmark coverage
(`extraction_summary.csv`), the frame rates and the labels before spending hours on the full run:

```bash
uv run python scripts/prepare_uta_rldd.py --subjects 01 02 13
uv run python scripts/extract_dataset.py --dataset uta_rldd --max-seconds 300 --workers 4
uv run python scripts/run_windows.py --dataset uta_rldd
```

**2. Full run** (re-prepare with `--overwrite` and extract without `--max-seconds`; extraction
resumes after interruptions):

```bash
uv run python scripts/prepare_uta_rldd.py --overwrite
uv run python scripts/prepare_nthu_video.py
uv run python scripts/extract_dataset.py --dataset uta_rldd --workers 6
uv run python scripts/extract_dataset.py --dataset nthu_video --workers 6
uv run python scripts/run_windows.py --dataset uta_rldd
uv run python scripts/run_windows.py --dataset nthu_video
uv run python scripts/pool_windows.py --name pooled_nthu_uta
```

**3. Cross-validated training and evaluation** (`run_cv.py`, configured in the `cv` section).
This replaces run_train.py's one-subject validation:

```bash
uv run python scripts/run_cv.py --dataset pooled_nthu_uta
uv run python scripts/spec_report.py --dataset pooled_nthu_uta
```

- **Outer folds** group by subject, using UTA's official folds when they are available.
- **Holdout.** The official NTHU evaluation subjects (`partition=eval`) are held out and scored once at the end.
- **Inside each fold**, the hyperparameters and the decision threshold are chosen by inner CV on that fold's training subjects only.
- **Training weights.** Each subject (or each source, then each subject within it) gets equal total weight, so long recordings and large datasets do not dominate.

Reports go to `reports/<dataset>/cv/`:

| File | Contents |
| --- | --- |
| `cv_summary.csv` | Per rung: accuracy, balanced accuracy, recall, specificity, macro-F1, ROC/PR-AUC, each with a subject-bootstrap 95% CI; false alerts per alert-hour, missed drowsy sessions and detection delay from replaying the model's window scores as alerts |
| `conditions_lighting.csv` | Day vs night with the 0.75 / 0.70 targets |
| `conditions_glasses.csv`, `conditions_source.csv` | The same metrics per eyewear condition and per dataset |
| `coverage.csv` | The share of windows that could be scored, by class and condition |
| `holdout_*.csv` | Results on the held-out subjects |
| `spec_compliance.md` | PASS / FAIL / INSUFFICIENT EVIDENCE / NOT MEASURED for Specs 1, 2, 5, 6 and 7 |

An accuracy spec counts as met only if the lower bound of its CI meets the target and at least
`evaluation.min_subjects_for_claim` people were measured.

The final models are refit on every CV subject. Export them as before:
`run_export.py --dataset pooled_nthu_uta`, then
`run_quantize_check.py --dataset pooled_nthu_uta --windows all`. Then set
`evaluation.window_alert.score_threshold` to the tuned threshold in `cv/final_model.json`. The
alert metrics above replay the model's own alerts; the device alerts on eye closure only
(`deploy.alert`).

**4. Experiments A–E** (`configs/experiments/`). Each experiment tests whether more data helps
on people the model never saw. Every run adds a row to `reports/experiments/summary.csv`:

```bash
uv run python scripts/run_experiment.py configs/experiments/A_baseline_audited.yaml  # Kaggle subset, CV
uv run python scripts/run_experiment.py configs/experiments/B_nthu_video.yaml
uv run python scripts/run_experiment.py configs/experiments/C_uta_rldd.yaml
uv run python scripts/run_experiment.py configs/experiments/D_transfer_nthu_to_uta.yaml
uv run python scripts/run_experiment.py configs/experiments/D_transfer_uta_to_nthu.yaml
uv run python scripts/run_experiment.py configs/experiments/D_pooled.yaml
uv run python scripts/spec_report.py --experiment D_pooled
```

Adopt a larger training set only if it improves new-driver results without raising false alerts or
lowering coverage. Confirm the final model on deployment-camera recordings of people who were never
used for training (run E adds a local training cohort; keep the test drivers out of it).

### Device, export and testing

**On your laptop camera** (Phase 11 pipeline; the same script runs on a Jetson):

```bash
uv run python scripts/run_device.py
```

1. **Calibration (first 15 s, `calibration.live_duration_s`):** look straight ahead with eyes open and keep still. The banner says
   CALIBRATING; if it is rejected (face not found, moving, eyes not open) it retries automatically.
2. **Running:** the alert follows two eye-closure rules:
   - **mild** (orange, WARNING): eyes closed 0.8 s;
   - **severe** (red, ALARM): eyes closed 2 s, or a second mild closure within 30 s of the last one;
   - **stop**: eyes open for 0.3 s (an alert stays on at least 1 s so it is noticed).

   Beeps accompany alerts (`--no-sound` to mute). Thresholds: `deploy.alert` in the config. Every
   5 s the last 30 s are also scored by the best trained model (`--model logistic_regression` etc.
   to choose; `--dataset` picks which training run); the score is shown and logged but does not
   raise alerts, because it stays high for the whole 30 s window after the eyes reopen.

   The 0.8 s value comes from `scripts/analyze_eye_closures.py --dataset nthu_ddd`
   (`reports/nthu_ddd/eye_closure_thresholds.csv`): per closure threshold, how often it would fire
   per hour of alert footage (false alarms) and of drowsy footage, for train+val and the test
   subject separately.
3. Press `q` to quit. Per-frame state and per-stage latency go to `reports/device/<timestamp>/`
   (`frames.csv`, `summary.json`).

Options: `--camera 1` for another camera, `--duration-s 600` to stop automatically, `--no-preview`
for headless runs, `--gpio` to drive the Jetson header pins in `deploy.gpio` (warning / alarm).

**Day/night switch** (`deploy.switch`, on by default): each window's mean frame brightness picks
the model. Bright windows go to the NTHU-DDD day model, and windows below `brightness_cut` go to
the DROZY night model (trained on infrared, lights-off video). The banner shows which one ran,
and `frames.csv` logs `brightness` and `route`. Night needs a day/night camera whose IR mode lights
the face. The shipped cut (83.9) was fitted on the two datasets, so re-fit it on your own camera:
record a few minutes in daylight and a few in the dark, then run `fit_switch_cut.py` and paste
the printed cut into `deploy.switch.brightness_cut`:

```bash
uv run python scripts/record_session.py --subject CAM --session day_1 --condition lighting=day
uv run python scripts/record_session.py --subject CAM --session night_1 --condition lighting=night
uv run python scripts/fit_switch_cut.py
```

Set `deploy.switch.enabled: false` to run the single day model.

**Testing the switch on yourself with a laptop webcam:** run `uv run python scripts/run_device.py`
and press `i` in the preview, or start with `--ir`, to simulate an IR camera. Frames turn monochrome
as in a day/night camera's IR mode. The banner shows the frame brightness, the cut, and which
model scored the last window. Dim the room: once a window's average brightness falls below the
cut, the night model takes over. `frames.csv` logs `ir_sim`, `brightness` and `route` for every
frame.

**Export for the device** (Phase 10) — reduce every trained model to plain numpy arrays (no
scikit-learn or XGBoost needed on the board), then check the export against the original:

```bash
uv run python scripts/run_export.py --dataset nthu_ddd          # data/exported/nthu_ddd/*.npz (float32)
uv run python scripts/run_quantize_check.py --dataset nthu_ddd  # reports/nthu_ddd/quantization_check.csv
```

The check re-runs validation with both versions and lists metrics side by side with their deltas;
a drop beyond `embedded.max_metric_drop` fails. `run_device.py` runs the exported model by default
and refuses one without a passing check whose recorded SHA-256 matches the file
(`--model-source trained` bypasses it for development only).

**Testing without a person** — `--replay` plays recorded frame lists through the live detector
(soak tests, latency on the board):

```bash
uv run python scripts/run_device.py --replay data/raw/nthu-ddd/sequences/001/glasses_sleepyCombination.txt --loop --duration-s 600 --no-preview --tag soak_replay
```

**Temporal neural network** (Phase 7, PyTorch) — a small 1D-CNN on each window's raw frame
sequence, trained and compared on the same split and validation windows as the ladder:

```bash
uv run python scripts/run_train_nn.py --dataset nthu_ddd
```

It adds a `temporal_cnn` row to `baseline_comparison.csv`, saves an INT8 numpy export (checked
like the others) and writes `reports/<dataset>/model_decision.md`: the network is only promoted,
and deployable, if it beats the best classical rung by `models.temporal_nn.promotion_margin`.
On NTHU-DDD it was not promoted (validation ROC-AUC 0.860 vs 0.979).

**On the Jetson** — the device needs no PyTorch, scikit-learn model files or training data:

1. `git clone` the repository on the board: it already contains the NTHU-DDD exports
   (`data/exported/nthu_ddd/`) and the model choice and quantization check
   (`reports/nthu_ddd/`). If you retrained, commit the new exports and reports, or copy them over
   with `scp -r` or a USB stick.
2. On the Jetson: install uv (`curl -LsSf https://astral.sh/uv/install.sh | sh`), then
   `uv sync --no-group train --no-group dev` (uv fetches Python 3.11 if the system Python is
   older) and `uv run python scripts/download_models.py`. MediaPipe needs a Linux aarch64 wheel
   for your JetPack; on an original Jetson Nano (JetPack 4, Ubuntu 18.04) it may not install, on
   Orin boards (JetPack 5/6) it should.
3. `uv run python scripts/check_device.py --gpio`: every line must say OK.
4. Wire the alert outputs to the header pins in `deploy.gpio` (BOARD numbering: 11 = warning,
   13 = alarm) through a transistor or driver board, never directly to a buzzer or motor.
5. `uv run python scripts/run_device.py --gpio --no-preview` (add `--duration-s 900` for the
   Phase 11 check). Use `--no-preview` over SSH without a display.

**Field tests** (Phase 12) — procedure in [data/field_test_procedure.md](data/field_test_procedure.md):

```bash
uv run python scripts/run_field_test.py --subject S07 --condition lighting=day   # fresh subject + protocol
uv run python scripts/run_device.py --duration-s 7200 --tag long_run --condition lighting=day
uv run python scripts/summarize_field_tests.py                                    # reports/field_test_summary.md
```

**Recording your own data** (Phase 9) — follow [data/collection_protocol.md](data/collection_protocol.md)
(consent, setup, conditions, what to tell the subject):

```bash
uv run python scripts/record_session.py --subject S01 --session day_1 --condition lighting=day --kss-start 3
uv run python scripts/label_session.py from-protocol data/raw/own/S01/day_1.session.json
uv run python scripts/run_extract.py data/raw/own/S01/day_1.avi --dataset own --subject S01
```

The recorder measures the camera's real frame rate, walks the subject through the timed protocol
in `configs/protocols/basic_v1.yaml` with on-screen prompts, and runs the Phase 3 calibration live
during the first segment, restarting it (discarding that attempt) if it is rejected. It writes
`data/raw/own/<subject>/<session>.avi` plus `.frames.csv` and `.session.json` (conditions, KSS
sleepiness ratings, calibration attempts, segment frames). `label_session.py` turns the protocol
timing (or a manual review: `manual` mode) into `data/raw/own/labels.csv` and `sessions.csv`.

**Pipeline smoke test without video** — a seeded synthetic dataset (not real data; its metrics
mean nothing about real-world accuracy, and its split/reports are gitignored):

```bash
uv run python scripts/make_synthetic_dataset.py
uv run python scripts/run_windows.py --dataset synthetic
uv run python scripts/run_train.py --dataset synthetic
uv run python scripts/run_eval_conditions.py --dataset synthetic
```

## Layout

| Path | Contents |
| --- | --- |
| `src/drowsiness/` | The library: `landmarks`, `features`, `calibration`, `windowing`, `datasets`, `models`, `evaluation`, `embedded`, `deploy` |
| `configs/default.yaml` | Every path, threshold, and hyperparameter — nothing is hardcoded in code |
| `scripts/` | One CLI entry point per phase |
| `tests/` | Mirrors `src/drowsiness/` |
| `data/` | `raw/`, `processed/`, `models/` are local-only; `splits/`, `exported/nthu_ddd/` and the night model `exported/drozy/ear_threshold.npz` are committed |
| `reports/` | Generated metrics, tables, and plots |
