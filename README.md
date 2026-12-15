# EVShield
### Multi-Modal Deep Learning-Based Cyberattack Detection for Electric Vehicle Charging Infrastructure

EVShield is a research-oriented, multi-modal intrusion-detection framework for Electric Vehicle Supply Equipment (EVSE). It investigates how network traffic, electrical power measurements, and host-level hardware/kernel telemetry can be used to identify cyberattacks against EV charging infrastructure.

The project is based on the **CICEVSE2024** dataset and studies both classical machine-learning and deep-learning approaches, modality-specific detection, a proposed weighted late-fusion architecture, and lightweight feature selection for resource-constrained charger hardware.

> **Research status:** EVShield is an experimental research project, not a production-ready EVSE security product. The tri-modal fusion results documented in the project report are simulated using synthetic probabilities. Measured fusion using reliably time-aligned real modality outputs, physical test-bed validation, and automatic mitigation remain future work.

---

## Table of contents

- [Why EVShield?](#why-evshield)
- [Problem statement](#problem-statement)
- [Threats covered](#threats-covered)
- [Key objectives and contributions](#key-objectives-and-contributions)
- [System architecture](#system-architecture)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Models and algorithms](#models-and-algorithms)
- [Evaluation metrics](#evaluation-metrics)
- [Experimental results](#experimental-results)
- [Important interpretation and limitations](#important-interpretation-and-limitations)
- [Technology stack](#technology-stack)

---

## Why EVShield?

An EV charging station is more than a power outlet. Electric Vehicle Supply Equipment (EVSE) contains embedded computing components that authenticate users, communicate with vehicles and backend systems, meter delivered energy, and participate in charging control.

This connectivity creates a cyber-physical attack surface. A compromised charger can suffer service disruption, unauthorized computation, or persistent unauthorized access. Detecting these events from network traffic alone can be difficult because some attacks primarily affect the charger's internal resource usage or physical power behaviour.

EVShield investigates three complementary telemetry sources:

| Modality | Example data | What it can reveal |
|---|---|---|
| Network | Network-flow features derived from traffic | Reconnaissance, unusual connections, and flooding behaviour |
| Power | Voltage, current, power, and cumulative work | Changes in electrical behaviour associated with device activity |
| Host / HPC | CPU and hardware performance counters, cache and kernel events | Resource exhaustion, unauthorized computation, and host-side behaviour |

The central idea is to study these views independently and combine their attack-probability outputs through a late-fusion design.

## Problem statement

Given observations from an EVSE session or time window:

- Network telemetry: `x_N`
- Power telemetry: `x_P`
- Host/HPC telemetry: `x_H`

the project considers a detector of the form:

```text
f(x_N, x_P, x_H) -> {Benign, Attack}
```

The detector should:

1. Identify both benign activity and malicious activity.
2. Keep false alarms low so legitimate charging is not unnecessarily interrupted.
3. Generalize to captures and attack scenarios not used during training.
4. Be computationally small and fast enough to be considered for embedded EVSE hardware.

A major challenge in the studied network data is the extreme class imbalance: **82 benign records versus 2,476,660 attack records**. Under this distribution, accuracy alone can make a weak benign-class detector appear successful.

## Threats covered

The CICEVSE2024 scenarios discussed in this project include:

| Threat | Description | Useful telemetry |
|---|---|---|
| Reconnaissance | Scanning and probing the charger to identify exposed services and potential weaknesses | Primarily network flows; host counters can provide additional evidence |
| Denial of Service (DoS) | Traffic floods or resource-exhaustion attempts that can disrupt legitimate charging activity | Network flows, host counters, and potentially power signals |
| Cryptojacking | Unauthorized cryptocurrency-mining activity that consumes charger computing resources | Host/HPC and power telemetry; network data may provide secondary evidence |
| Backdoor | A hidden access mechanism that enables an attacker to return to a compromised device | Primarily host events, with possible network evidence |

The project studies binary **Benign vs Attack** detection. The report also describes scenario labels where available; it does not claim that every experiment is a fully validated multi-class attack classifier.

## Key objectives and contributions

- Audit the dataset before training, including label distribution, missing values, duplicates, and feature quality.
- Investigate data leakage and exclude labels and identifying metadata from model inputs.
- Establish classical machine-learning and deep-learning network baselines.
- Analyse power and host/HPC telemetry independently.
- Design a seven-configuration modality-ablation study for late fusion.
- Investigate feature reduction and the trade-off between model size, latency, and detection performance.
- Evaluate with minority-class-aware metrics instead of relying on accuracy alone.

## System architecture

EVShield is organized as three parallel detection branches followed by a late-fusion stage.

```text
                  EVSE telemetry
                        |
          +-------------+-------------+
          |             |             |
          v             v             v
     Network flows   Power signals   Host / HPC events
          |             |             |
          v             v             v
     Preprocessing  Preprocessing  Preprocessing
          |             |             |
          v             v             v
     Network model  Power model    Host model
          |             |             |
          v             v             v
      P(net)        P(power)        P(host)
          \             |             /
           \            |            /
            +-----------+-----------+
                        |
                        v
                Weighted late fusion
                        |
                        v
                 Benign or Attack
```

### Late-fusion formulation

The initial weighted probability design is:

```text
P(Attack) = 0.4 * P(net)
          + 0.2 * P(power)
          + 0.4 * P(host)
```

The weights are **initial values**, not final optimized parameters. The project report recommends tuning them on validation data.

Late fusion is intentional: records from separate modalities should only be combined when a defensible time-window or session-level alignment exists. Idle/charging state and OCPP/ISO 15118 interface information are retained as metadata in the described design.

**Important:** The reported fusion ablation uses synthetic probability predictions. It demonstrates the proposed design and is not evidence of measured real-world fusion performance.

## Dataset

### CICEVSE2024

EVShield uses the **CICEVSE2024** dataset, collected by the Canadian Institute for Cybersecurity from an EVSE test bed.

The dataset provides:

- **Network traffic:** packet captures and flow records involving EVSE communication interfaces, including OCPP and ISO 15118.
- **Power consumption:** time, shunt voltage, bus voltage, current, power, and cumulative work.
- **Host events:** hardware performance counters (such as instructions, cache misses, TLB misses, and CPU migrations) and kernel events (such as scheduler, system-call, and network-device events).
- **Context metadata:** charger setup, idle/charging state, interface, and attack scenario where available.

### Network-label distribution reported in the project

| Label | Records |
|---|---:|
| Attack | 2,476,660 |
| Benign | 82 |
| Unlabelled (excluded from supervised training) | 267,958 |
| **Total** | **2,744,700** |

The attack-to-benign ratio among labelled records is approximately **30,200:1**. The small number of benign examples makes benign-class metrics statistically unstable, especially when a test set contains only a handful of benign records.

## Methodology

The research workflow follows these stages.

### 1. Dataset audit

Before modelling, the data is examined for:

- Record and feature counts.
- Class distribution and missing labels.
- Missing and infinite values.
- Duplicate records.
- Constant and near-constant features.
- Invalid values and feature ranges.

Unlabelled network records are excluded from supervised training in the reported label-count analysis.

### 2. Data-leakage investigation

The project takes steps to prevent models from learning experiment identifiers rather than attack behaviour:

- `Label` and `Scenario` are not used as input features.
- Capture and experiment filenames are excluded from model inputs.
- Fixed attacker/victim IP addresses, MAC addresses, ports, and timestamps are examined for capture-identifying information and excluded where they act as identifiers.
- A capture-held-out (grouped) evaluation is included for selected network machine-learning models.

A grouped split is important because randomly distributing highly related records across training and test sets can produce overly optimistic results.

### 3. Network machine-learning baselines

The reported classical models are:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- Multi-Layer Perceptron (MLP)

### 4. Network deep-learning models

The reported deep-learning models are:

- Deep Neural Network (DNN)
- One-Dimensional Convolutional Neural Network (1D-CNN)

The report's deep-learning results use a standard random hold-out split. A capture-held-out deep-learning rerun is identified as future work.

### 5. Power analysis

Power telemetry includes voltage, current, power, and cumulative work. The project analyses this low-dimensional modality independently and reports stand-alone model results.

### 6. Host/HPC feature selection

The host stream can contain hundreds of counters, including redundant or near-constant features. The staged feature-selection pipeline is:

1. **Variance filtering:** remove constant and near-constant counters.
2. **Correlation filtering:** remove redundant highly correlated counters.
3. **Mutual information:** rank remaining features by their relationship with the target.
4. **Model-based importance:** use Random Forest and XGBoost feature importance.
5. **Top-K selection:** evaluate feature subsets containing 50, 30, 20, and 10 features.

### 7. Multi-modal fusion ablation

Seven configurations are considered:

| ID | Configuration |
|---|---|
| F1 | Network only |
| F2 | Power only |
| F3 | Host/HPC only |
| F4 | Network + Power |
| F5 | Network + Host/HPC |
| F6 | Power + Host/HPC |
| F7 | Network + Power + Host/HPC |

The documented ablation is a **simulation using synthetic probabilities**, not a measured experiment using aligned real outputs from all three modalities.

### 8. Lightweight model optimization

The project compares the full feature set with Top-50, Top-30, Top-20, and Top-10 feature configurations. Model size and per-sample inference latency are recorded alongside Macro-F1.

## Models and algorithms

| Category | Models / techniques |
|---|---|
| Classical ML | Logistic Regression, Decision Tree, Random Forest, XGBoost, MLP |
| Deep learning | DNN, 1D-CNN |
| Feature selection | Variance filter, correlation filter, mutual information, Random Forest importance, XGBoost importance |
| Fusion | Weighted late fusion of modality-level attack probabilities |
| Network feature extraction | NFStream for converting PCAP traffic into flow-level records where required |

## Evaluation metrics

EVShield reports metrics intended to expose the performance of both classes.

| Metric | Purpose |
|---|---|
| Accuracy | Overall fraction of correctly classified records |
| Precision | Fraction of predicted positive (Attack) records that are actually attacks |
| Recall | Fraction of actual attacks detected |
| F1-score | Harmonic mean of precision and recall |
| Benign-class F1 | Measures detection quality for the scarce benign class |
| Macro-F1 | Unweighted mean of the Benign and Attack F1-scores |
| False Positive Rate (FPR) | Fraction of benign records incorrectly flagged as attacks |
| False Negative Rate (FNR) | Fraction of attacks missed by the detector |
| ROC-AUC | Ability to rank attack records above benign records across thresholds |
| Training time | Model training cost |
| Inference latency | Per-sample prediction cost |
| Model size | Storage footprint of the trained model |

In this project, Attack is treated as the positive class. Macro-F1 is particularly important because it gives the rare benign class the same weight as the dominant attack class.

## Experimental results

The following values are transcribed from the project report and presentation. They belong to different experiments and evaluation settings; they should not be compared as if they all came from one identical test protocol.

### Network machine-learning results

On the standard hold-out test set, all five classical models achieved at least 99.99% accuracy, but benign-class F1 ranged from approximately 0.45 to 0.69.

| Model | Macro-F1 | Benign F1 |
|---|---:|---:|
| Logistic Regression | 0.725 | 0.450 |
| Decision Tree | 0.779 | 0.558 |
| Random Forest | 0.764 | 0.528 |
| XGBoost | 0.729 | 0.459 |
| MLP | 0.844 | 0.688 |

The MLP achieved the strongest Macro-F1 among these reported network ML baselines. The test set contained 414,369 flows, including only 14 benign records; therefore, benign-class metrics have very low support and are unstable.

### Capture-held-out evaluation

The report provides capture-held-out results for selected classical network models:

| Model | Macro-F1 |
|---|---:|
| Random Forest | 0.755 |
| XGBoost | 0.715 |

For the reported XGBoost confusion matrix, 37 of 414,355 attack flows were missed and all 14 benign flows were classified correctly. The small benign test support remains an important limitation.

### Deep-learning results

| Model | Accuracy | Recall | Macro-F1 | Training time |
|---|---:|---:|---:|---:|
| DNN | 0.9998 | 0.999 | 0.9995 | 5.98 s |
| 1D-CNN | 0.9993 | 0.999 | 0.9984 | 19.45 s |

These results use a standard random hold-out split, **not** a capture-held-out split. They are therefore potentially optimistic and are not directly comparable with the capture-held-out results above.

### Stand-alone power and host/HPC results

The report records:

- Power modality Macro-F1: **1.0000**
- Host/HPC modality Macro-F1: **0.9964**

These are stand-alone random-split results. They require stricter generalization testing before being treated as evidence of deployment performance.

### Simulated fusion results

The report's synthetic-probability ablation records:

| Configuration | Macro-F1 |
|---|---:|
| Network only | 0.9974 |
| Power only | 0.9986 |
| Host only | 0.9882 |
| Network + Power | 0.9998 |
| Network + Host | 0.9998 |
| Power + Host | 0.9997 |
| All three modalities | 1.0000 |

**These are simulated values, not measured multi-modal detection results.** Real fusion requires correctly aligned network, power, and host observations and evaluation on measured modality outputs.

### Lightweight model results

The Top-10 feature configuration reduced the reported model size from **159.38 KB to 23.44 KB**, an **85.3% reduction**. The report also records latency decreasing from **0.01151 ms to 0.00927 ms per sample**.

The reported Macro-F1 remained 1.000 across the feature-count settings on the random split. This result has not yet been confirmed with capture-held-out evaluation.

## Important interpretation and limitations

The results should be read in the context of the following limitations:

1. **Very few benign records:** the network data contains only 82 benign records, and the cited test set contains 14. Benign-class metrics are consequently unstable.
2. **Different evaluation protocols:** the standard hold-out, capture-held-out, and modality-specific experiments do not all use the same split or settings.
3. **Random-split deep learning and modality results:** DNN, 1D-CNN, power, host/HPC, and lightweight results reported here use a standard random hold-out, not capture-held-out evaluation.
4. **Simulated fusion:** the fusion ablation uses synthetic probability predictions. It does not establish that real tri-modal fusion improves detection.
5. **Temporal alignment:** meaningful fusion requires justified window-level or session-level alignment across the modalities.
6. **Single-run experiments:** the report identifies repeated runs, confidence intervals, and significance testing as further work.
7. **No embedded-device validation yet:** model size and per-sample latency were estimated/measured in a workstation or laptop CPU environment. Peak RAM, CPU utilization, and throughput on target EVSE hardware were not measured.
8. **No automatic mitigation:** the described detector is passive; it classifies activity and raises alerts. Automated response and mitigation are future work.

For these reasons, EVShield should be presented as a research prototype and experimental framework rather than a validated production security system.

## Technology stack

The project report identifies the following tools and libraries:

| Technology | Role |
|---|---|
| Python | Main programming language |
| Pandas | Data loading and tabular processing |
| NumPy | Numerical processing |
| scikit-learn | Classical ML, preprocessing, data splitting, and evaluation |
| XGBoost | Gradient-boosted tree classifier |
| TensorFlow / PyTorch | Deep-learning framework(s) used for the DNN and 1D-CNN experiments, as applicable to the implementation |
| NFStream | PCAP-to-flow feature extraction where required |
| Matplotlib / Seaborn | Plots, figures, and confusion matrices |
| Jupyter Notebook / VS Code | Development environment |

The exact installed package versions should be taken from the dependency file in the repository, if provided.

