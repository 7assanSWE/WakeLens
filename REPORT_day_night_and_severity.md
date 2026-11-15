# WakeLens: how the day/night model switch and the mild/severe levels work

This report covers the code on branch `claude/peaceful-sagan-nuk6xq`, which is the same as `main` at commit `65a2c80`.

---

## Q1. What decides whether the system uses the day model or the night model?

**The only input is image brightness: the mean gray level (0–255) of the camera frames in the current 30-second window.** If that value is below a fixed cut, the night model runs. Otherwise the day model runs. The decision does not use the clock, the time of day, a light sensor, the camera's IR-mode flag, colour or saturation, face or landmark quality, or anything the model outputs.

### Steps

1. **Brightness of each frame.** `src/drowsiness/evaluation/switch.py:19-21`
   ```python
   def frame_brightness(frame):
       return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
   ```
   The BGR frame is converted to grayscale and every pixel is averaged.
   This runs on every frame in `RealtimePipeline.process` (`src/drowsiness/deploy/pipeline.py:196`), and the value is stored in the rolling window buffer (`pipeline.py:245`).

2. **Brightness of the window.** The window is `windowing.window_s = 30` s long and is scored every `step_s = 5` s (`configs/default.yaml:82-83`). When it is scored, the window's brightness is the **mean of the per-frame brightness values across the whole 30 s buffer** (`pipeline.py:254-257`):
   ```python
   if isinstance(model, ModelSwitch):
       result.route, model = model.choose(float(buffer["brightness"].mean()))
   ```

3. **The routing rule.** `src/drowsiness/deploy/model.py:151-153`
   ```python
   def route(self, brightness):
       return NIGHT if brightness < self.cut else DAY
   ```
   - `brightness < cut` → **night** model
   - `brightness >= cut` → **day** model
   - If brightness is NaN (not measured), `NaN < cut` evaluates to False, so the day model runs.

4. **The cut and the two models** come from config (`configs/default.yaml:147-153`) and are loaded by `load_device_model` (`model.py:161-187`):
   ```yaml
   switch:
     enabled: true
     night_dataset: drozy       # near-infrared, lights-off video
     night_model: null          # null = best on validation
     brightness_cut: 83.9
   ```
   - Day model: the model chosen for the main dataset (NTHU-DDD). The shipped one is `logistic_regression`.
   - Night model: the best model on the DROZY validation set, which is `ear_threshold`.
   - Setting `enabled: false` disables switching, and the day model runs on every window.
   - The cut must be strictly between 0 and 255 (`model.py:141-142`).

### Where 83.9 comes from

`fit_switch_cut` (`switch.py:106-121`) sets the cut **halfway between the brightest night-source training window and the darkest day-source training window**:
```python
return float((night.max() + day.min()) / 2)
```
If the two brightness ranges overlap, it raises an error, because one threshold could not separate them.

- `scripts/run_eval_switch.py` fits the cut on the **training split only**. The night source is DROZY and the day source is NTHU-DDD.
- Result (`reports/combined/day_night_approaches.md`): DROZY training windows reach at most 39.7 and NTHU windows start at 128.1, so the cut is (39.7 + 128.1) / 2 ≈ **83.9**.
- In `switch_report.csv`, every DROZY window was routed to the night model and every NTHU window to the day model.
- `scripts/fit_switch_cut.py` re-fits the cut on your own recordings using the same midpoint rule. It reads windows from sessions tagged `lighting: day/night` in their `.session.json`, and you paste the printed value into `deploy.switch.brightness_cut`.

### Caveats noted in the repo

- **"Night" means a dark image, not night-time.** DROZY's IR camera lights the face itself, so its lights-on and lights-off sessions have similar gray levels (about 16–36). In practice the switch separates the **camera type** (a dark IR image versus a bright RGB webcam), not room lighting (`day_night_approaches.md`).
- **Switching is delayed by up to one window.** Because the 30 s window is averaged, a sudden change in lighting only moves the route once enough of the window's frames are on the other side of the cut. The route is re-evaluated every 5 s.
- **The `--ir` / `i` simulation** (`src/drowsiness/deploy/camera.py:28`) makes the frame monochrome but keeps its brightness. Turning it on does **not** by itself switch to the night model. Only darkening the image below the cut does.
- `frames.csv` logs `brightness` and `route` (`day`/`night`) for every frame (`session.py:239`).

---

## Q2. What decides whether drowsiness is labelled mild or severe?

"Mild" and "severe" are names used only at the ESP32 hardware interface. Internally the system uses three alert levels (`src/drowsiness/deploy/alert.py:24-29`):

| Internal `AlertLevel` | ESP32 command (`outputs.py:207-213`) | Pin (`warning_controller.py:30-32`) | Laptop / GPIO equivalent |
|---|---|---|---|
| `NONE` (0) | `stop()` | 33 | no alert |
| `WARNING` (1) | **`mild()`** | 7 | orange banner, beep every 3 s, GPIO pin 11 |
| `ALARM` (2) | **`severe()`** | 15 | red banner, beep every 0.7 s, GPIO pin 13 |

**So mild = `WARNING` and severe = `ALARM`.** The level comes from the deterministic `AlertController` in `alert.py`, not directly from one model output. It has **two independent paths**, and the reported level is the **higher** of the two (`alert.py:88-94`).

### Path A: window scores (sustained drowsiness), `on_window` in `alert.py:96-131`

Every 5 s the model (day or night, picked as in Q1) gives the 30 s window a score.

1. A window counts as **drowsy** if `score >= score_threshold` (0.5).
2. **NONE → WARNING (mild):** after `windows_to_warn` = **2 consecutive drowsy windows**. The time of the warning is recorded.
3. **WARNING → ALARM (severe):** if drowsiness continues (the latest window is still drowsy) and **at least `escalate_after_s` = 10 s** have passed **since the warning was raised**.
   ```python
   elif (self._window_level == AlertLevel.WARNING
         and self._drowsy_run > 0
         and t_s - self._warned_at >= p.escalate_after_s):
       self._window_level = AlertLevel.ALARM
   ```
4. **Clearing:** `windows_to_clear` = **2 consecutive non-drowsy windows** drop either WARNING or ALARM straight back to NONE. The clear check runs before the escalation check.

On this path, **severity depends on how long drowsiness lasts, not on how high the score is.** A score of 0.51 and a score of 0.99 have the same effect. What matters is how many drowsy windows occur in a row and how long the driver stays drowsy after the warning.

With the default 5 s step, the 10 s escalation means the **2nd drowsy window after the warning** (warning time + 10 s) triggers ALARM. That is about 15 s after the first drowsy window ends, as long as no two non-drowsy windows in a row appear in between.

### Path B: eye closure per frame (microsleep), `on_frame` in `alert.py:133-152`

This runs on every frame and is independent of the model and the windows.

- The running eye-closure time is measured in `pipeline.py:227-235`. The eye counts as closed when `EAR / calibrated EAR baseline < ear_norm_closed_threshold` (0.7, `default.yaml:63`).
- **Eyes continuously closed for ≥ `eyes_closed_alarm_s` = 2.0 s → immediate ALARM (severe).** This skips WARNING.
- The alarm stays latched until the eyes are **open again** (closure = 0) **and** at least `alarm_min_s` = 3.0 s have passed since it fired.
- Frames where the face is not measured (NaN) neither raise nor clear this alarm.

### Summary

| Result | Condition |
|---|---|
| **Mild** (`WARNING`) | 2 consecutive 30 s windows score ≥ 0.5, and no eyes-closed alarm is active |
| **Severe** (`ALARM`) | **either** (a) still drowsy at least 10 s after the warning, **or** (b) eyes closed continuously for 2 s or more |
| Back to none | 2 consecutive windows below 0.5 (window path), **and** eyes open with the eyes-closed alarm older than 3 s (frame path) |

All thresholds are in `deploy.alert` in `configs/default.yaml:137-143`.

### ESP32 delivery details (`src/drowsiness/deploy/outputs.py:186-259`)

These affect **when** the commands are sent, not how severity is decided:

- A command is sent only when the target level **changes**. `mild()` and `severe()` are single 0.1 s pulses, not held signals.
- Pressing the physical **STOP** button silences the current level. Nothing more is sent until the level **rises above** that level (for example mild → severe) or returns to NONE. After a STOP press there is a **2 s lockout** during which mild and severe commands are ignored and retried on later frames (`warning_controller.py:46, 92-103`).
- At startup and after calibration, the ESP32 plays indicator patterns made of mild/severe pulses (`STARTUP_PATTERN`, `READY_PATTERN`). These do not mean drowsiness was detected, and a real alert interrupts them.
- No alert can fire until the **30 s live calibration** has been accepted, because the pipeline skips scoring and eye-closure tracking while calibrating (`pipeline.py:206-221`).
