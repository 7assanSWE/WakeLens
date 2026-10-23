# Day ≥ 75% and night ≥ 70%: one general model or a switch?

Generated 2026-10-23. Requirement: **both** day accuracy ≥ 0.75 and night accuracy ≥ 0.70.

## Approaches

- **General:** one model for every image. The ladder is trained on NTHU-DDD and DROZY combined
  (`combine_datasets.py`). Two training variants were tried:
  - as-is;
  - with both datasets weighted equally (NTHU training windows repeated 27×; one-off experiment,
    not committed).
- **Switch:** the NTHU-selected model (`logistic_regression`, the shipped one) runs on bright
  windows and the DROZY-selected model (`ear_threshold`) on dark ones. A window's brightness is
  the mean gray level of its frames (every 15th frame sampled). The cut is fitted on training
  people only.

Everything else is `main`'s method: frozen subject-independent splits (union of the two
datasets'
splits, so every approach meets the same people), selection by validation ROC-AUC, accuracy at
threshold 0.5. Reproduce with `scripts/run_eval_switch.py`, which writes `switch_report.csv` and
`night_per_subject.csv`.

## Results

| Approach | Day (NTHU), test | Night (DROZY), test | Day, val | Night, val | Both targets on test |
| --- | --- | --- | --- | --- | --- |
| Shipped model only | **0.879** | 0.613 | 0.984 | 0.323 | no |
| General, as-is (selects `ear_threshold`) | 0.773 | **0.715** | 0.852 | 0.627 | yes, +0.023 / +0.015 |
| General, datasets weighted equally (selects `ear_threshold`) | 0.773 | 0.715 | 0.852 | 0.627 | yes, same model |
| **Switch** | **0.879** | **0.715** | **0.984** | 0.627 | **yes, +0.129 / +0.015** |

Both general variants pick `ear_threshold`. Equal weighting lifts logistic regression's
validation ROC-AUC from 0.29 to 0.54, which is still below the threshold's 0.73.

The switch routed **all 4,122 windows** to the intended model. Training DROZY windows reach a
brightness of at most 39.7 and NTHU windows start at 128.1, so the cut is 83.9.

## Which is better

**The switch.** It keeps the shipped model's day accuracy (0.879 vs 0.773) and matches the
general model at night, because both use the same night model. The general model gives up day
accuracy and gains nothing at night.

## What neither approach fixes: night is not reliably above 0.70

Night accuracy is set by the night model, which is the same `ear_threshold` in both approaches.
Per person (`night_per_subject.csv`):

- 6 of 13 DROZY night subjects reach 0.70.
- The mean per person is 0.616, and accuracy on the training people's own windows is 0.583.
- Over all 78 possible two-person test sets, only **38%** reach 0.70 (median 0.641).

So the 0.715 test result comes from a favourable pair of test people.

The failures are people who rated themselves sleepy (KSS ≥ 7) with eyes open: subjects 11
(0.00), 14 (0.21) and 10 (0.28). Each DROZY session has a single self-rated label, and an
eye-based model cannot match it in those sessions.

## The switch on the real device: what this test does not show

- The switch separates the two **cameras**, not the room lighting. DROZY's infrared camera
  lights the face itself, so lights-on test 1 (gray 18–31) and lights-off tests (16–36) look
  the same. Its "night" means a dark infrared image.
- The device uses a USB webcam (`data/collection_protocol.md`). In real darkness a plain webcam
  sees no face, so the night model needs an IR camera with IR illumination, like DROZY's.
- The cut of 83.9 is fitted to these two datasets. It must be re-fitted on footage from the
  device's own camera, in daylight and in the dark.
