# Night evaluation on DROZY

Generated 2026-10-23. Same pipeline, split rule, model ladder, selection and evaluation as
NTHU-DDD (`run_windows` → `run_train` → `run_eval_conditions`, default config); only the dataset
adapter is new.

## Data

DROZY (Massoz et al., WACV 2016): 14 subjects filmed with a near-infrared Kinect camera during
three 10-minute psychomotor vigilance tests. Test 1 is rested with the room lights on (`day`);
tests 2 and 3 come after about 21 and 28 hours awake with the lights off (`night`). The label is
per session: drowsy when the subject's pre-test KSS rating is at least 7.

36 sessions were usable (the dataset lost 9-1, 10-2, 12-2, 12-3, 13-3; 7-1 has no KSS). Face
detection on the dark infrared video failed on 0.7% of frames on average, with no
preprocessing (worst: 03/test3 at 22.8%).

Frozen split `data/splits/drozy_split.json` (seed 42, 0.70/0.15/0.15): train 10 subjects, val
05 and 13, test 02 and 09.

## Results

The ladder picked `ear_threshold` (best validation ROC-AUC, 0.689). The learned rungs scored
below chance on validation (ROC-AUC 0.15–0.46): with one label per session and 10 training
people, they learn who the subject is rather than how drowsy they are.

| Split | Lighting | Subjects | Windows | Drowsy | Accuracy | Recall | Specificity | ROC-AUC | Target 0.70 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test | night | 02, 09 | 439 | 52% | **0.715** | 0.961 | 0.450 | 0.939 | meets |
| test | day | 02 | 102 | 0% | 1.000 | – | 1.000 | – | (day target 0.75: meets) |
| val | night | 05, 13 | 322 | 65% | 0.627 | – | – | 0.814 | misses |

Supplementary, not part of the pipeline: the shipped device model (NTHU-DDD
`logistic_regression`, unchanged) on the same DROZY test windows scores night accuracy 0.613
(recall 0.943, specificity 0.256, ROC-AUC 0.899). Day accuracy is 0.922.

## Verdict

On the frozen test split the night accuracy is 0.715, which meets the >70% specification.
The margin is thin, though. On the validation people the same model scores only 0.627 at night.
Its errors are mostly false alarms on alert night sessions (specificity 0.45). The shipped
NTHU model, used unchanged, does not meet the night target.

## Limitations

- The test result rests on 2 people (439 windows). One different person could move it by more
  than the margin.
- Lighting and sleepiness are confounded. Every `day` session is rested and alert, so the day
  row measures only specificity. The day specification remains with NTHU-DDD.
- Labels are self-rated once per 10-minute session, not per moment.
- The task is a lab reaction-time test, not driving. The camera is near-infrared, so it shows
  dark-room performance with active IR lighting, not an RGB camera at night.
- Timing follows the container frame rate, as for NTHU-DDD. The 15-fps recordings run up to ~5%
  longer than their true 10 minutes.

## License

DROZY is for research and evaluation only, with no redistribution or modification. The dataset
is not in this repository: download it from https://orbi.uliege.be/handle/2268/191620. Raw
videos, features and the other DROZY-trained models stay local (git-ignored). Committed: these
reports, the split, and the night model the device runs
(`data/exported/drozy/ear_threshold.npz`, a single EAR threshold, also listed in
`baseline_comparison.csv`). Cite: Q. Massoz, T. Langohr, C. François, J. G. Verly, "The ULg
multimodality drowsiness database (called DROZY) and examples of use", WACV 2016.
