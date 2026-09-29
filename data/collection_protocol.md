# Data Collection Protocol (v1)

How to record, calibrate, and label our own drowsiness sessions so that every session is
comparable. Follow it exactly for every subject; if something has to change, bump the version
(here and in the protocol YAML name) and note it in the session notes.

Scripts: `scripts/record_session.py` → `scripts/label_session.py` → the normal pipeline
(`run_extract.py` → `run_features.py` → `run_windows.py`). Timed segments and on-screen prompts
come from `configs/protocols/basic_v1.yaml`.

---

## 1. Consent and privacy (before anything else)

Face video is personal data.

- Every subject reads and signs the project consent form **before** recording. Explain: what is
  recorded (face video, webcam), why (training a drowsiness detector for a course project), where
  it is stored (team members' machines only, never uploaded or shared publicly), and that they can
  withdraw at any time and have their recordings deleted.
- Subjects are identified only by a pseudonymous ID (`S01`, `S02`, …). Keep the ID ↔ name list
  on paper or in one private file, **never** in this repository.
- Recordings live under `data/raw/own/`, which is gitignored. Do not commit, email, or upload them.
- Never pressure anyone to be genuinely sleep-deprived or to record while unsafe. We record
  *acted* drowsiness in a static seat, never while actually driving.

## 2. Equipment and setup

- **Camera:** the same USB webcam (or the target board's camera) for every session, at its
  default resolution. Note its model in the session notes the first time.
- **Position:** mounted at dashboard height, 50–80 cm from the face, roughly centered, tilted so
  the whole face (forehead to chin) is in frame with some margin. Do not move it mid-session.
- **Seat:** the subject sits as if driving, looking at a fixed point straight ahead ("the road")
  slightly above the camera.
- **Lighting:**
  - `day`: normal room or daylight, face evenly lit, no strong light directly behind the subject.
  - `night`: room lights off, only a dim light source (e.g. a screen at low brightness below the
    camera, like a dashboard). The face must still be visible in the preview.
- **Background:** plain if possible; nobody else in frame.

## 3. Conditions to cover

Record every subject under **both** lighting conditions: at least one `day` and one `night`
session. Phase 8 compares day vs night, and its confound check needs the same people under both;
otherwise a day/night gap could just be a difference between people.

| Tag (`--condition`) | Values | Required |
| --- | --- | --- |
| `lighting` | `day`, `night` | yes (the recorder refuses to start without it) |
| `glasses` | `no`, `yes` | recommended: record the subject's usual state |

Session IDs: `<lighting>_<n>`, e.g. `day_1`, `night_1`, `night_2`.

## 4. Before each session (checklist)

1. Consent signed; subject ID assigned.
2. `python scripts/download_models.py` has been run once on this machine.
3. Camera mounted and framed (use the preview), lighting set for the condition.
4. Ask the subject for their **KSS** rating (see §6). Also ask, and put in `--notes`: hours slept
   last night, time since waking, caffeine in the last 4 hours.
5. Close other apps that use the camera.

## 5. What to tell the subject (read this aloud)

> "This takes about four minutes. Sit as if you are driving and look at the point straight ahead.
> The screen will tell you what to do; each step lasts 20 to 60 seconds.
>
> The first 30 seconds are calibration: look straight ahead with your eyes open and relaxed, and
> keep your head still. Blink normally. If calibration fails we simply repeat it.
>
> After that you will be asked to act a little sleepy: slow heavy blinks, letting your eyes close
> for two or three seconds, yawning, and letting your head nod forward. Do it naturally; don't
> exaggerate. At the end you will be asked to look wide awake again.
>
> You can stop at any time; just tell me."

Then start the recording:

```bash
uv run python scripts/record_session.py --subject S01 --session day_1 \
    --condition lighting=day --condition glasses=no \
    --kss-start 3 --notes "slept 7h, awake 5h, 1 coffee 2h ago"
```

## 6. Protocol segments (`basic_v1`, 220 s)

| # | Segment | Duration | Label | Prompt on screen |
| --- | --- | --- | --- | --- |
| 1 | `calibration` | 30 s | alert (0) | Look straight ahead, eyes open, relaxed; keep still |
| 2 | `alert_drive` | 60 s | alert (0) | Drive normally: look ahead, check mirrors, blink normally |
| 3 | `slow_blinks` | 30 s | drowsy (1) | Slow, heavy blinks, as if fighting sleep |
| 4 | `eye_closures` | 30 s | drowsy (1) | Let eyes close for 2–3 s at a time, then reopen |
| 5 | `yawning` | 20 s | drowsy (1) | Yawn a few times, naturally |
| 6 | `head_nods` | 20 s | drowsy (1) | Let the head nod forward slowly, then recover |
| 7 | `recovery` | 30 s | alert (0) | Wide awake again: look ahead, normal blinking |

The calibration segment must equal `calibration.duration_s` in `configs/default.yaml`; the loader
checks this.

**KSS (Karolinska Sleepiness Scale)**, asked before and after every session:
1 extremely alert · 2 very alert · 3 alert · 4 rather alert · 5 neither alert nor sleepy ·
6 some signs of sleepiness · 7 sleepy, no effort to stay awake · 8 sleepy, some effort to stay
awake · 9 very sleepy, great effort to keep awake, fighting sleep.

## 7. Metadata recorded per session

Written automatically to `data/raw/own/<subject>/<session>.session.json`:

- subject and session IDs, condition tags, protocol name, notes, camera index;
- KSS before (`kss_start`) and after (`kss_end`);
- recording time (UTC), frame size, fps (probed before recording and measured during it), frames;
- every calibration attempt with its verdict and rejection reasons;
- each segment's start and stop frame (truncated if stopped early), plus `stopped_early` and
  `camera_failed` flags.

Alongside it: `<session>.avi` (the video, MJPG) and `<session>.frames.csv` (real capture time of
every frame).

## 8. If calibration is rejected

The recorder shows the reasons and offers a retry (`r`) or quit (`q`). A rejected attempt is
discarded, so the saved video always starts with the accepted calibration.

| Reason | Usual cause | Fix |
| --- | --- | --- |
| `no_valid_frames` / `too_few_valid_frames` | Face not found: out of frame, too dark, strong backlight, hand on face | Re-frame, add light, remove backlight |
| `ear_spread_too_wide` | Head moving, looking around, talking | Ask the subject to keep still and look at the fixed point |
| `ear_baseline_too_low` | Squinting, eyes half-closed, glare on glasses | Ask for relaxed open eyes; tilt the glasses or the light |

After the maximum number of attempts (`recording.max_calibration_attempts`) the session is still
saved but flagged; the offline pipeline will skip it. Prefer re-recording it under a new session ID.

## 9. After each session

1. Ask for the second KSS rating (the recorder prompts for it).
2. Label it. Protocol timing is the default:

   ```bash
   uv run python scripts/label_session.py from-protocol data/raw/own/S01/day_1.session.json
   ```

   To correct the labels by eye (e.g. the subject laughed during a drowsy segment), use
   `manual` mode instead; it replaces that session's labels.
3. Run it through the pipeline:

   ```bash
   uv run python scripts/run_extract.py data/raw/own/S01/day_1.avi --dataset own --subject S01
   uv run python scripts/run_features.py data/processed/own/S01/day_1.parquet
   ```

   Once several subjects are recorded: `run_windows.py --dataset own`, then `run_train.py`.
4. Check the logs: the face-detection failure rate from `run_extract` should be low (it warns
   above `landmarks.warn_failure_rate`).

## 10. Known limitations

- **Acted drowsiness is not real drowsiness.** Acted blinks and nods are exaggerated and more
  regular than real ones, so models trained only on this data will likely overestimate real-world
  accuracy. Use it to exercise the pipeline and hardware. Public datasets differ here too:
  UTA-RLDD records genuinely drowsy states, while NTHU-DDD's drowsiness is largely acted by its
  participants; say which kind of data a number comes from whenever it is reported. The KSS
  ratings let us check how sleepy our subjects actually were.
- Protocol labels assume the subject followed the prompt for the whole segment; transitions take a
  second or two. Review with `manual` mode if in doubt.

## 11. Dry-run checklist (Phase 9 Definition of Done)

One team member records themself end to end:

- [ ] `record_session.py` completes the full protocol; calibration accepted
- [ ] `label_session.py from-protocol` writes `data/raw/own/labels.csv` and `sessions.csv`
- [ ] `run_extract.py` reads the `.avi` without modification and reports a low failure rate
- [ ] `run_features.py` runs on the result
