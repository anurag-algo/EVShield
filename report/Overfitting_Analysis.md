# EVShield: Grouped Evaluation and Class Imbalance

## What this run evaluates

Complete source CSV captures are kept in only one partition. The `file_id` and
capture/flow identifiers and absolute timestamps are not model features.
Training rows are capped at 80,000 after splitting; the held-out test captures
are evaluated in full. This is a more realistic test than randomly splitting
rows from the same capture.

## Held-out split

| Partition | Rows | Source files |
|---|---:|---:|
| Training (sampled) | 80,000 | 44 |
| Test (all held-out rows) | 414,369 | 12 |

| Test class | Rows |
|---|---:|
| Benign | 14 |
| Attack | 414,355 |

## Random Forest and XGBoost results

| Model                   |   Train Accuracy |   Test Accuracy |   Test Benign Rows |   Test Attack Rows |   Test Precision (Benign) |   Test Recall (Benign) |   Test F1 (Benign) |   Test Precision (Attack) |   Test Recall (Attack) |   Test F1 (Attack) |   Test Macro-F1 |   Test ROC-AUC |   Accuracy Gap |   Training Time (s) |
|:------------------------|-----------------:|----------------:|-------------------:|-------------------:|--------------------------:|-----------------------:|-------------------:|--------------------------:|-----------------------:|-------------------:|----------------:|---------------:|---------------:|--------------------:|
| Random Forest (Grouped) |         0.99995  |        0.999935 |                 14 |             414355 |                  0.341463 |                      1 |           0.509091 |                         1 |               0.999935 |           0.999967 |        0.754529 |       0.999998 |        1.5e-05 |                5.79 |
| XGBoost (Grouped)       |         0.999938 |        0.999911 |                 14 |             414355 |                  0.27451  |                      1 |           0.430769 |                         1 |               0.999911 |           0.999955 |        0.715362 |       0.999997 |        2.7e-05 |                2.43 |

![Class-wise F1 on grouped held-out captures](../figures/01_ml_model_comparison.png)

![XGBoost normalized confusion matrix](../figures/04_confusion_matrix.png)

## Interpretation

The test set contains only 14 benign rows
against 414,355 attack rows. Consequently,
accuracy rounds to nearly 100% even while the models misclassify benign traffic.
In this run, Random Forest benign F1 is
0.5091
and XGBoost benign F1 is
0.4308.
These are the relevant caveats—not evidence of a perfect detector.

The small benign test count makes these estimates unstable. Collect more benign
captures and evaluate across multiple capture-level splits before claiming
robust generalization. A small train/test accuracy gap alone does not establish
that overfitting is absent.
