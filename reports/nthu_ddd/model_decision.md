# Model decision (Phase 7)

Generated 2026-09-30 18:37. Rule: promote the temporal network only if its validation roc_auc beats the best classical rung by at least 0.020.

| Model | accuracy | recall | specificity | f1 | roc_auc | pr_auc |
| --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 0.984 | 1.000 | 0.857 | 0.991 | 0.976 | 0.997 |
| temporal_cnn | 0.770 | 0.759 | 0.857 | 0.854 | 0.860 | 0.978 |

**Decision: the temporal network is NOT promoted.** Its validation roc_auc is 0.860 vs 0.976 for logistic_regression (difference -0.116, required +0.020).

Validation set: 61 windows from 1 subject(s), 54 drowsy. With so few subjects and alert windows every number here is uncertain; revisit the decision with more data.

The device keeps the best classical rung (logistic_regression); the network is marked non-deployable in baseline_comparison.csv.
