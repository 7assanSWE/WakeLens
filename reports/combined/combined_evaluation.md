# One model on NTHU-DDD + DROZY

Generated 2026-10-23. Question: is one model trained on both datasets better than the
separate models?

## Method

Unchanged pipeline (`run_train`, `run_eval_conditions`, default config). The NTHU-DDD run was
first rebuilt from the Kaggle archive. It reproduces `main` exactly: same validation table, day
test accuracy 0.879. `scripts/combine_datasets.py` stacks the two window tables. Subject IDs are
prefixed (`drozy-02`), and the split is the **union of the two frozen splits**, so all three
models are validated and tested on the same people:

- test: NTHU 001, DROZY 02 and 09;
- validation: NTHU 002, DROZY 05 and 13.

Training data is 103 NTHU windows plus 2,799 DROZY windows (about 1:27).

## Results

The combined ladder selects `ear_threshold` (validation ROC-AUC 0.730), like DROZY alone. Its
fitted threshold (0.882) is almost the NTHU and DROZY ones (0.883, 0.882), so it scores the same
as either single-dataset threshold.

Accuracy of each candidate model for the device:

| Model | NTHU day, test | DROZY night, test | NTHU day, val | DROZY night, val |
| --- | --- | --- | --- | --- |
| NTHU-only `logistic_regression` (shipped) | **0.879** | 0.613 (misses) | 0.984 | 0.323 |
| DROZY-only `ear_threshold` | 0.773 | **0.715** | 0.852 | 0.627 |
| Combined `ear_threshold` (selected) | 0.773 | **0.715** | 0.852 | 0.627 |
| Combined `logistic_regression` (not selected) | 0.636 | 0.540 | 0.656 | 0.084 |

Targets: day 0.75, night 0.70. Only the threshold model meets both on test, with margins of
+0.023 and +0.015. On the validation people it misses night (0.627).

Merging hurts every learned model on NTHU. On the NTHU test, logistic regression drops from 0.879
to 0.636 and random forest from 0.818 to 0.803; XGBoost stays at 0.818. None of them work on
DROZY's validation people, whether trained on DROZY alone or combined. Their night ROC-AUC is
0.04–0.22, worse than chance.

## Why the learned models fail

DROZY gives each 10-minute session one self-rated KSS score, and several faces disagree with
the rating:

- Validation subject 13 rated test 1 KSS 6 and test 2 KSS 3. Their face looks drowsier in test
  1 (PERCLOS 0.25 vs 0.17, blink rate 78 vs 49 per minute).
- Validation subject 05 rated tests 2-3 as drowsy with PERCLOS of only 0.06–0.09.
- Training subject 11 rated KSS 7 with wide-open eyes (PERCLOS 0.04, EAR above baseline).

Learned models fit these labels, and DROZY outweighs NTHU 27 to 1, so they lose the NTHU signal
too. The threshold has only one learned number, so it cannot overfit.

DROZY also mixes frame rates. All lights-off sessions of subjects 1-8 run at 15 fps and are
mostly drowsy. Their blink rate and closure durations are measured on a coarser clock than the
30 fps sessions, which adds another cue unrelated to drowsiness.

## Verdict

Merging the datasets into one trained model is **not better**. The selected combined model is
the same EAR threshold DROZY selects alone, so merging adds nothing to it, and merging makes the
learned models worse.

The real decision is which single model the device runs:

- **Shipped logistic regression:** strong in the day (0.879) but fails at night (0.613).
- **EAR threshold:** meets both targets on test (0.773 / 0.715), but by thin margins on 2-3
  people, and misses night on the validation people.

## Limitations

- Every test number rests on 1 NTHU and 2 DROZY people.
- DROZY's night is an infrared lab reaction-time test, and its labels are session-level self
  reports.
