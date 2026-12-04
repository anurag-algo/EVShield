import os
import pandas as pd
import numpy as np
import time
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
from ml_utils import sample_training_rows

PROCESSED_DATA_PATH = os.path.join("..", "data", "processed", "network_clean.csv")
RESULTS_DIR = os.path.join("..", "results")
REPORT_PATH = os.path.join("..", "report", "Overfitting_Analysis.md")


def write_overfitting_report(
    results_df,
    train_rows,
    test_rows,
    train_groups,
    test_groups,
    train_class_counts,
    test_class_counts,
):
    table = results_df.to_markdown(index=False)
    train_class_table = train_class_counts.rename_axis("Class").reset_index(name="Rows").to_markdown(index=False)
    test_class_table = test_class_counts.rename_axis("Class").reset_index(name="Rows").to_markdown(index=False)
    benign_test_rows = int(test_class_counts.get(0, 0))
    report = f"""# EVShield: Overfitting Control and Model Evaluation

## What was corrected

The earlier benchmark used a random row split. Network-flow rows from the same
capture could therefore appear in both training and test sets, making the test
set easier than genuinely unseen traffic. The old label conversion also treated
every value other than `Benign` or `0` as an attack, including `Unlabelled`.

The pipeline now preserves the source CSV as `file_id`, excludes unknown labels,
removes flow IDs and absolute capture timestamps, and holds out complete source
files before model fitting. The source identifier is used only for grouping and
is never passed to a classifier. Training data may be capped for runtime, but
the held-out test files are evaluated in full.
The evaluation selects a reproducible file-level split from 50 candidates that
contains both classes in both partitions.

## Results

| Evaluation detail | Value |
|---|---:|
| Training rows used | {train_rows:,} |
| Held-out test rows | {test_rows:,} |
| Training source files | {train_groups:,} |
| Held-out source files | {test_groups:,} |

### Held-out test class support

Class `0` = Benign; class `1` = Attack.
The benchmark preserves the naturally observed test distribution; it does not
oversample the test data.

{test_class_table}

> **Important:** The held-out test contains only {benign_test_rows} benign rows.
> Scores for the benign class and overall accuracy are therefore highly
> uncertain; more benign captures are required before claiming robust
> generalization.

### Training class support

Class `0` = Benign; class `1` = Attack.

{train_class_table}

### Model metrics

{table}

## How to read the results

- **Train Accuracy vs Test Accuracy:** a large positive train-minus-test gap is
  a warning sign of overfitting. A small gap with strong test scores is better
  evidence of generalization to unseen capture files.
- **Test Precision / Recall:** measure attack predictions on held-out files.
  For an intrusion detector, missed attacks (low recall) deserve particular
  attention.
- **Benign F1:** measures benign recognition separately; the very small test
  support makes this metric especially uncertain in this dataset.
- **Test Macro-F1:** gives both classes equal weight, which is important when
  benign and attack records are imbalanced.
- **Test ROC-AUC:** measures ranking quality and is only defined when the
  held-out test set contains both classes.

Random Forest is regularized with bounded tree depth and larger minimum leaf
sizes. XGBoost uses shallower trees, row/feature subsampling, stronger L2
regularization, and a lower learning rate. These settings reduce model
complexity; they do not guarantee good generalization, so the file-level test
metrics and train/test gap remain the deciding evidence.

## Reproduce

From the `scripts` directory, run:

```text
python 04_clean_network.py
python 05_train_ml.py
```

The cleaned dataset must be rebuilt so it contains the true `file_id` values.
If source CSVs are unavailable, do not report the old random-split scores as
unseen-file performance.
"""
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as report_file:
        report_file.write(report)

def run_phase2_ml():
    print("Loading cleaned network dataset...")
    df = pd.read_csv(PROCESSED_DATA_PATH)

    if "file_id" not in df.columns:
        raise ValueError(
            "The cleaned dataset has no file_id provenance. Re-run "
            "04_clean_network.py on the source CSVs before evaluating."
        )

    # Separate features and target
    X = df.drop(columns=['binary_label', 'target_label', 'file_id'], errors='ignore')
    
    # Keep only numeric features for training
    X = X.select_dtypes(include=[np.number])
    y = df['binary_label']
    groups = df['file_id']

    if groups.nunique() < 2:
        raise ValueError("At least two source files are required for a grouped train/test split.")
    if y.nunique() < 2:
        raise ValueError("The cleaned dataset must contain both benign and attack records.")

    print(f"Dataset shape for training: {X.shape}")

    # Hold out complete source files so near-duplicate flows cannot cross splits.
    splitter = GroupShuffleSplit(n_splits=50, test_size=0.2, random_state=42)
    train_idx = test_idx = None
    for candidate_train_idx, candidate_test_idx in splitter.split(X, y, groups):
        if y.iloc[candidate_train_idx].nunique() == 2 and y.iloc[candidate_test_idx].nunique() == 2:
            train_idx, test_idx = candidate_train_idx, candidate_test_idx
            break
    if train_idx is None:
        raise ValueError(
            "Could not create a file-level split containing both classes in "
            "train and test. More labeled source files are needed."
        )

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    train_groups = groups.iloc[train_idx].nunique()
    test_groups = groups.iloc[test_idx].nunique()

    # Cap only the training rows; keep every held-out row for the final estimate.
    X_train, y_train = sample_training_rows(X_train, y_train, max_rows=100000)
    train_groups = groups.loc[X_train.index].nunique()

    # Standardize numerical features for models that are sensitive to scale.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Initialize Phase 2 Classical ML Models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_lambda=5.0,
            gamma=0.1,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
        "MLP Classifier": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42)
    }

    results = []
    confusion_rows = []

    print("\nStarting Model Training and Evaluation...\n" + "="*50)
    for name, model in models.items():
        print(f"Training {name}...")
        start_time = time.time()
        
        # Train
        if name in ["Logistic Regression", "MLP Classifier"]:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_train_pred = model.predict(X_train_scaled)
            y_prob = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None
        else:
            if name == "XGBoost":
                class_counts = y_train.value_counts()
                class_weights = {
                    label: len(y_train) / (len(class_counts) * count)
                    for label, count in class_counts.items()
                }
                model.fit(X_train, y_train, sample_weight=y_train.map(class_weights))
            else:
                model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_train_pred = model.predict(X_train)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

        train_time = round(time.time() - start_time, 2)

        # Metrics calculation
        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        benign_precision = precision_score(y_test, y_pred, pos_label=0, zero_division=0)
        benign_recall = recall_score(y_test, y_pred, pos_label=0, zero_division=0)
        benign_f1 = f1_score(y_test, y_pred, pos_label=0, zero_division=0)
        attack_f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        auc = roc_auc_score(y_test, y_prob) if y_prob is not None else np.nan
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

        results.append({
            "Model": name,
            "Train Accuracy": round(train_accuracy, 6),
            "Test Accuracy": round(test_accuracy, 6),
            "Test Benign Rows": int(y_test.value_counts().get(0, 0)),
            "Test Attack Rows": int(y_test.value_counts().get(1, 0)),
            "Test Precision (Benign)": round(benign_precision, 6),
            "Test Recall (Benign)": round(benign_recall, 6),
            "Test F1 (Benign)": round(benign_f1, 6),
            "Test Precision (Attack)": round(prec, 6),
            "Test Recall (Attack)": round(rec, 6),
            "Test F1 (Attack)": round(attack_f1, 6),
            "Test Macro-F1": round(macro_f1, 6),
            "Test ROC-AUC": round(auc, 6),
            "Accuracy Gap": round(train_accuracy - test_accuracy, 6),
            "Training Time (s)": train_time
        })
        confusion_rows.append({
            "Model": name,
            "True Negative": int(tn),
            "False Positive": int(fp),
            "False Negative": int(fn),
            "True Positive": int(tp),
        })

        print(
            f"Done in {train_time}s | Train Acc: {train_accuracy:.6f} | "
            f"Test Acc: {test_accuracy:.6f} | Test Macro-F1: {macro_f1:.6f} | "
            f"Accuracy Gap: {train_accuracy - test_accuracy:.6f}"
        )

    # Save Results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_df = pd.DataFrame(results)
    results_csv = os.path.join(RESULTS_DIR, "ml_results.csv")
    results_df.to_csv(results_csv, index=False)
    confusion_csv = os.path.join(RESULTS_DIR, "ml_confusion_matrices.csv")
    pd.DataFrame(confusion_rows).to_csv(confusion_csv, index=False)
    write_overfitting_report(
        results_df,
        len(X_train),
        len(X_test),
        train_groups,
        test_groups,
        y_train.value_counts().sort_index(),
        y_test.value_counts().sort_index(),
    )

    print("\n" + "="*50)
    print("PHASE 2 ML EVALUATION COMPLETE")
    print(results_df.to_string(index=False))
    print(f"\nResults saved to: {results_csv}")
    print(f"Confusion matrices saved to: {confusion_csv}")
    print(f"Overfitting analysis saved to: {REPORT_PATH}")

if __name__ == "__main__":
    run_phase2_ml()