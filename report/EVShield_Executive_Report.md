# EVShield: Multi-Modal EV Charger Attack Detection System
## Executive Project & Benchmark Report

---

### 1. Executive Summary
EVShield is a multi-modal intrusion detection framework designed for Electric Vehicle Supply Equipment (EVSE). It captures and analyzes telemetry across three distinct physical and computational layers: Network Flows, Power Consumption, and Host/HPC Event Logs.

---

### 2. Phase 2: Random Forest and XGBoost — Capture-Held-Out Results
> **Read this instead of overall accuracy:** the held-out test has 14 benign rows and 414,355 attack rows. That imbalance makes overall accuracy look almost perfect even when benign detection is substantially weaker. The entire source capture is held out; IDs and absolute timestamps are excluded as features.

| Model                   |   Test F1 (Benign) |   Test F1 (Attack) |   Test Macro-F1 |   Test Recall (Benign) |   Test Recall (Attack) |   Accuracy Gap |
|:------------------------|-------------------:|-------------------:|----------------:|-----------------------:|-----------------------:|---------------:|
| Random Forest (Grouped) |           0.509091 |           0.999967 |        0.754529 |                      1 |               0.999935 |        1.5e-05 |
| XGBoost (Grouped)       |           0.430769 |           0.999955 |        0.715362 |                      1 |               0.999911 |        2.7e-05 |

![Capture-held-out class F1](../figures/01_ml_model_comparison.png)

![XGBoost class-normalized confusion matrix](../figures/04_confusion_matrix.png)

The grouped run is the primary Phase 2 result. Its smaller training sample is not a second independent test. See [Overfitting Analysis](./Overfitting_Analysis.md) for counts, metrics, and limitations.

### 3. Phase 3: Deep Learning Benchmarks
> **Legacy baseline:** These saved results have not been rerun with source-file holdout evaluation.

| Model   |   Accuracy |   Recall |   Macro-F1 |   Training Time (s) |
|:--------|-----------:|---------:|-----------:|--------------------:|
| DNN     |     0.9998 |    0.999 |     0.9995 |                5.98 |
| 1D-CNN  |     0.9993 |    0.999 |     0.9984 |               19.45 |

### 4. Phase 4: Multi-Source Modality Analysis
> **Legacy baseline:** These saved results have not been rerun with source-file holdout evaluation.

| Modality   |   Accuracy |   Recall |   Macro-F1 |   Training Time (s) |
|:-----------|-----------:|---------:|-----------:|--------------------:|
| Power      |     1      |   1      |     1      |                0.29 |
| Host/HPC   |     0.9964 |   0.9928 |     0.9964 |                0.3  |

### 5. Phase 5: Multi-Modal Decision Fusion Ablation
> **Simulation results:** Phase 5 generates synthetic probability predictions. These are illustrative and are not measurements from held-out EVSE capture data.

| Configuration                                  |   Accuracy |   Precision |   Recall |   Macro-F1 |   ROC-AUC |   Latency (ms/sample) |
|:-----------------------------------------------|-----------:|------------:|---------:|-----------:|----------:|----------------------:|
| F1: Network Only                               |     0.9959 |      0.9986 |   0.9962 |     0.9974 |    0.9999 |                0.0016 |
| F2: Power Only                                 |     0.9978 |      0.9994 |   0.9977 |     0.9986 |    1      |                0.0005 |
| F3: Host Only                                  |     0.9812 |      0.9954 |   0.981  |     0.9882 |    0.9985 |                0.0006 |
| F4: Network + Power                            |     0.9997 |      0.9997 |   0.9999 |     0.9998 |    1      |                0.0005 |
| F5: Network + Host                             |     0.9997 |      0.9999 |   0.9996 |     0.9998 |    1      |                0.0005 |
| F6: Power + Host                               |     0.9996 |      0.9999 |   0.9996 |     0.9997 |    1      |                0.0005 |
| F7: Network + Power + Host (EVShield Proposed) |     1      |      1      |   1      |     1      |    1      |                0.0005 |

![Illustrative multi-modal ablation](../figures/02_multimodal_ablation.png)

### 6. Phase 6: Lightweight Edge Hardware Optimization
> **Legacy baseline:** These saved results have not been rerun with source-file holdout evaluation.

| Features Used   |   Num Features |   Accuracy |   Recall |   Macro-F1 |   Estimated Size (KB) |   Latency (ms/sample) |
|:----------------|---------------:|-----------:|---------:|-----------:|----------------------:|----------------------:|
| All Features    |             68 |          1 |        1 |          1 |                159.38 |               0.01151 |
| Top 50          |             50 |          1 |        1 |          1 |                117.19 |               0.01081 |
| Top 30          |             30 |          1 |        1 |          1 |                 70.31 |               0.01009 |
| Top 20          |             20 |          1 |        1 |          1 |                 46.88 |               0.01026 |
| Top 10          |             10 |          1 |        1 |          1 |                 23.44 |               0.00927 |

![Lightweight model size and latency](../figures/03_lightweight_tradeoff.png)

