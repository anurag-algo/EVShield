# Capture-Level Evaluation of Machine-Learning-Based Intrusion Detection for Electric Vehicle Charging Infrastructure

**Authors:** [Add author names]  
**Affiliations:** [Add affiliations]  
**Corresponding author:** [Add name and email]

> **Draft status:** This is a conservative conference-paper draft based on the
> repository's current capture-held-out network results. It is not submission
> ready: the held-out test contains only 14 benign flows, the evaluation uses
> one selected group split, and the dataset's publication metadata and author
> information are not present in the project. Do not describe the synthetic
> multimodal simulation or legacy row-split results as measured performance.

## Abstract

Electric vehicle supply equipment (EVSE) connects charging infrastructure to
vehicle, network, and management systems, creating a need for intrusion
detection that is evaluated on traffic not seen during training. This study
examines a binary network-flow classification pipeline using the
CICEVSE2024-labeled EVSE traffic included with the project. To reduce
capture-level leakage, complete source CSV files are assigned to either the
training or test partition; capture identifiers, flow identifiers, endpoint
addresses and ports, and absolute timestamps are excluded from model inputs.
Random Forest and XGBoost are trained on a capped, 80,000-row training sample
and evaluated on all 414,369 rows in the selected held-out captures. The test
contains 14 benign and 414,355 attack rows. Random Forest achieves an attack
F1 of 0.999967 and macro-F1 of 0.754529; XGBoost achieves an attack F1 of
0.999955 and macro-F1 of 0.715362. Both classify all 14 benign test rows as
benign, but respectively classify 27 and 37 attack rows as benign. The
extreme class imbalance makes accuracy and benign-class estimates unstable.
These results are preliminary evidence that capture-level evaluation can
change the interpretation of near-perfect row-level scores; they do not
establish robust EVSE deployment performance. Additional benign captures,
repeated group-level evaluation, and independent-device testing are required.

**Keywords:** electric vehicle charging, EVSE, intrusion detection, network
flows, group-aware evaluation, class imbalance

## 1. Introduction

Electric vehicle charging systems exchange traffic among charging stations,
vehicles, and charging-management services. An intrusion detector for this
setting must distinguish malicious activity from normal operation while
generalizing beyond the specific capture in which a model was trained. Random
row-level partitioning can overstate performance when related flows from the
same capture appear on both sides of the split.

This paper evaluates a binary network-flow classification pipeline using
capture-level holdout. The scope is deliberately narrower than the project's
three-modality concept: the available grouped result is for network flows only.
Power-consumption and host-event results in the repository use legacy
row-level evaluation, while the reported fusion ablation is generated from
synthetic predictions. Neither is used as evidence for a measured multimodal
detector.

The study makes three limited contributions:

1. It documents a reproducible preprocessing and file-grouped evaluation
   procedure for the included EVSE network-flow data.
2. It reports class-specific metrics and test-set support alongside aggregate
   scores, making the effect of the observed class imbalance explicit.
3. It identifies the evidence needed before the system can be described as a
   validated EVSE detector.

## 2. Data and Methods

### 2.1 Dataset and task

The project includes labeled network CSV captures for EVSE-A and EVSE-B and
describes the data and testbed in the accompanying dataset documentation [1].
The model-building script reads the CSV captures and maps the provided label
fields to two classes: benign (0) and attack (1). Unrecognized or missing
labels are excluded rather than automatically treated as attacks.

The existing grouped evaluation artifact reports 44 source files in the
training partition and 12 source files in the test partition. After
preprocessing, training rows are capped at 80,000. The full held-out partition
is evaluated without downsampling and contains 414,369 rows: 14 benign and
414,355 attack. This is the support of the reported experiment, not evidence
that these rows represent independent charging sessions or devices.

### 2.2 Preprocessing and features

The cleaning pipeline retains the source-file identifier for grouping but
excludes it from the model input. It also removes configured flow identifiers,
endpoint IP and MAC addresses, ports, and absolute timestamp fields; filters
unknown labels; removes rows with missing or non-finite values; and drops
constant numeric features. The classifier receives numeric features only.
The project reports 68 numeric network features in its feature-count
benchmark. That count should be re-confirmed from the exact cleaned dataset
used to regenerate the grouped results before submission.

### 2.3 Capture-level split

The experiment uses `GroupShuffleSplit` with source CSV as the group, a 20%
group holdout, and random seed 42. The script searches up to 50 candidate
splits and selects the first candidate containing both classes in both
partitions. This prevents a source CSV from appearing in both partitions, but
it is one selected split rather than repeated cross-validation or a
class-stratified group split. Training rows are capped after splitting, and
the held-out captures are evaluated in full.

### 2.4 Models

The evaluated models are:

- **Random Forest:** 200 trees, maximum depth 12, minimum split size 10,
  minimum leaf size 5, square-root feature sampling, and
  `balanced_subsample` class weighting [2].
- **XGBoost:** 300 trees, maximum depth 4, learning rate 0.05, row and feature
  subsampling of 0.8, minimum child weight 5, L2 regularization of 5, and
  gamma 0.1. Training uses inverse-frequency sample weights [3].

The reported test metrics use a 0.5 decision threshold. The project artifact
does not document hyperparameter selection on a separate validation set;
therefore these settings should be treated as the evaluated configuration, not
as a claimed optimum.

### 2.5 Metrics

We report precision, recall, and F1 separately for benign and attack classes,
macro-F1, ROC-AUC, accuracy, and the confusion counts recorded by the
evaluation script. Because the positive label is attack, missed attacks are
attack false negatives. The benign precision is especially informative here:
it measures the proportion of rows predicted benign that are actually benign.
Macro-F1 gives equal weight to the two classes, but remains uncertain when one
class has very little test support.

## 3. Results

### 3.1 Held-out capture performance

| Model | Test accuracy | Benign precision | Benign recall | Benign F1 | Attack precision | Attack recall | Attack F1 | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.999935 | 0.341463 | 1.000000 | 0.509091 | 1.000000 | 0.999935 | 0.999967 | 0.754529 | 0.999998 |
| XGBoost | 0.999911 | 0.274510 | 1.000000 | 0.430769 | 1.000000 | 0.999911 | 0.999955 | 0.715362 | 0.999997 |

![Class-wise F1 on held-out captures](../figures/01_ml_model_comparison.png)

The confusion counts are:

| Model | Benign correctly classified | Benign predicted as attack | Attack predicted as benign | Attack correctly classified |
|---|---:|---:|---:|---:|
| Random Forest | 14 | 0 | 27 | 414,328 |
| XGBoost | 14 | 0 | 37 | 414,318 |

![XGBoost class-normalized confusion matrix](../figures/04_confusion_matrix.png)

Both models classify all 14 benign test rows as benign. However, each also
labels some attack rows as benign. This yields benign precision of 0.341 for
Random Forest and 0.275 for XGBoost, despite benign recall of 1.0. Accuracy
alone obscures this behavior because attack rows account for nearly the entire
test set. The test support is too small to treat the benign-class estimates or
the absence of false alarms in these 14 rows as evidence of a reliable
false-alarm rate.

### 3.2 Results not used as empirical evidence

The repository also contains:

- deep-learning and lightweight-model scores produced with random row splits;
- power and host-event results produced with random row splits; and
- a multimodal fusion script that creates synthetic labels and synthetic
  probability predictions.

These are not capture-held-out evaluations of real, aligned multimodal
measurements and are excluded from the results and conclusions of this paper.
In particular, the synthetic fusion score of 1.0 must not be presented as
measured EVSE performance.

## 4. Discussion

The main result is methodological: changing the evaluation unit from rows to
source captures yields a more demanding and more deployment-relevant test than
randomly splitting rows from the same capture. It also makes the support of
each class visible. The observed attack F1 is very high, but the tiny benign
support and attack-to-benign errors prevent a broad claim that the models
reliably separate benign and malicious EVSE traffic.

The result should be interpreted as a preliminary, dataset-specific
benchmark, not as evidence of operational readiness. The current split does
not test generalization to a separately collected charging station, a new
device model, a new attack campaign, or a later time period. Nor does binary
classification establish the ability to identify individual attack families.
The project’s multimodal concept remains a hypothesis until network, power,
and host data are aligned by time and session and evaluated together on
capture-disjoint partitions.

## 5. Limitations and Required Follow-up

The following limitations must be addressed before submission as a validated
detector study:

1. **Insufficient benign test support:** only 14 benign rows occur in the
   selected test partition. Collect more independent benign captures and
   preserve them as held-out groups.
2. **Single selected split:** report repeated group-level splits or
   group-stratified cross-validation, with variation and confidence intervals.
   Keep a final untouched test set for model selection and threshold decisions.
3. **Dataset provenance:** add the dataset's full publication citation, DOI
   (if available), collection protocol, capture counts, label definitions,
   and permissions/licensing.
4. **External validity:** evaluate on a separate EVSE/device or collection
   campaign and report results by attack family as well as binary class.
5. **Threshold and operational metrics:** select thresholds using training
   validation data only; report false alarms per unit time or session and
   missed-attack rates with uncertainty.
6. **Multimodal validation:** align measured network, power, and host data by
   a documented session/time key, then rerun each modality and fusion method
   using the same group-disjoint partitions. Do not substitute synthetic
   predictions for collected observations.
7. **Reproducibility:** record package versions, hardware, feature schema,
   exact split file IDs, random seeds, and the commands used to regenerate
   every table and figure.

## 6. Conclusion

This paper reports a capture-held-out evaluation of Random Forest and XGBoost
for binary EVSE network-flow classification. The selected test contains
414,355 attack rows but only 14 benign rows. Attack F1 is 0.999967 for Random
Forest and 0.999955 for XGBoost, while macro-F1 is 0.754529 and 0.715362,
respectively. The disparity and limited benign support show why a near-perfect
accuracy or attack score is not sufficient evidence of a dependable
intrusion detector. Broader claims—including multimodal performance and
deployment readiness—require more balanced, repeated, and externally
collected capture-level evaluation.

## References

[1] CICEVSE2024 EVSE dataset and accompanying project documentation, including
the network-traffic, host-event, and power-consumption README files and
testbed/attack documentation. **Complete the dataset publication citation,
authors, venue, year, and DOI before submission; these details are not
available in the current project files.**

[2] L. Breiman, “Random Forests,” *Machine Learning*, vol. 45, pp. 5–32,
2001, doi: 10.1023/A:1010933404324.

[3] T. Chen and C. Guestrin, “XGBoost: A Scalable Tree Boosting System,” in
*Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge
Discovery and Data Mining*, 2016, pp. 785–794,
doi: 10.1145/2939672.2939785.

[4] Scikit-learn developers, “GroupShuffleSplit,” *scikit-learn User Guide*.
Available: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html

## Submission checklist

- Replace author, affiliation, and corresponding-author placeholders.
- Confirm the target conference template, page limit, citation style, and
  anonymization requirements.
- Obtain and verify the full CICEVSE2024 dataset citation and data-use terms.
- Regenerate the cleaned dataset and grouped results from the included raw
  captures; verify row counts, feature count, file-group counts, and metrics.
- Increase benign capture support and add repeated/group-held-out evaluation.
- Add confidence intervals, per-attack-family results, and external-device
  evaluation where available.
- Remove this draft-status notice only after the evidence and required
  metadata have been completed.
