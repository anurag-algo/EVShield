import os
import pandas as pd
import numpy as np
import time
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from ml_utils import sample_training_rows

PROCESSED_DATA_PATH = os.path.join("..", "data", "processed", "network_clean.csv")
RESULTS_DIR = os.path.join("..", "results")
REPORT_PATH = os.path.join("..", "report", "Overfitting_Analysis.md")

def run_grouped_ml():
    print("Loading cleaned dataset for session-aware evaluation...")
    df = pd.read_csv(PROCESSED_DATA_PATH)

    if 'file_id' not in df.columns:
        raise ValueError(
            "The cleaned dataset has no file_id provenance. Re-run "
            "04_clean_network.py on the source CSVs before evaluating."
        )

    X = df.drop(columns=['binary_label', 'target_label', 'file_id'], errors='ignore')
    X = X.select_dtypes(include=[np.number])
    y = df['binary_label']
    groups = df['file_id']

    if groups.nunique() < 2 or y.nunique() < 2:
        raise ValueError("Grouped evaluation requires multiple source files and both classes.")

    # Select a deterministic file-level split that has both classes on both sides.
    gss = GroupShuffleSplit(n_splits=50, test_size=0.2, random_state=42)
    train_idx = test_idx = None
    for candidate_train_idx, candidate_test_idx in gss.split(X, y, groups):
        if y.iloc[candidate_train_idx].nunique() == 2 and y.iloc[candidate_test_idx].nunique() == 2:
            train_idx, test_idx = candidate_train_idx, candidate_test_idx
            break
    if train_idx is None:
        raise ValueError("Could not create a file-level split with both classes in train and test.")

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    train_groups = groups.iloc[train_idx].nunique()
    test_groups = groups.iloc[test_idx].nunique()

    print(
        f"Group split -> Train: {len(X_train)} rows/{train_groups} files | "
        f"Test: {len(X_test)} rows/{test_groups} files"
    )

    X_train, y_train = sample_training_rows(X_train, y_train, max_rows=80000)
    train_groups = groups.loc[X_train.index].nunique()

    models = {
        "Random Forest (Grouped)": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost (Grouped)": xgb.XGBClassifier(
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
        )
    }

    results = []
    confusion_rows = []
    for name, model in models.items():
        print(f"Training {name}...")
        start_time = time.time()
        if name == "XGBoost (Grouped)":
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
        y_prob = model.predict_proba(X_test)[:, 1]
        test_accuracy = accuracy_score(y_test, y_pred)
        train_accuracy = accuracy_score(y_train, y_train_pred)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        
        train_time = round(time.time() - start_time, 2)
        
        results.append({
            "Model": name,
            "Train Accuracy": round(train_accuracy, 6),
            "Test Accuracy": round(test_accuracy, 6),
            "Test Benign Rows": int(y_test.value_counts().get(0, 0)),
            "Test Attack Rows": int(y_test.value_counts().get(1, 0)),
            "Test Precision (Benign)": round(precision_score(y_test, y_pred, pos_label=0, zero_division=0), 6),
            "Test Recall (Benign)": round(recall_score(y_test, y_pred, pos_label=0, zero_division=0), 6),
            "Test F1 (Benign)": round(f1_score(y_test, y_pred, pos_label=0, zero_division=0), 6),
            "Test Precision (Attack)": round(precision_score(y_test, y_pred, zero_division=0), 6),
            "Test Recall (Attack)": round(recall_score(y_test, y_pred, zero_division=0), 6),
            "Test F1 (Attack)": round(f1_score(y_test, y_pred, pos_label=1, zero_division=0), 6),
            "Test Macro-F1": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 6),
            "Test ROC-AUC": round(roc_auc_score(y_test, y_prob), 6),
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

    results_df = pd.DataFrame(results)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_df.to_csv(os.path.join(RESULTS_DIR, "ml_grouped_results.csv"), index=False)
    confusion_df = pd.DataFrame(confusion_rows)
    confusion_df.to_csv(os.path.join(RESULTS_DIR, "ml_grouped_confusion_matrices.csv"), index=False)

    report = f"""# EVShield: Grouped Evaluation and Class Imbalance

## What this run evaluates

Complete source CSV captures are kept in only one partition. The `file_id` and
capture/flow identifiers and absolute timestamps are not model features.
Training rows are capped at 80,000 after splitting; the held-out test captures
are evaluated in full. This is a more realistic test than randomly splitting
rows from the same capture.

## Held-out split

| Partition | Rows | Source files |
|---|---:|---:|
| Training (sampled) | {len(X_train):,} | {train_groups} |
| Test (all held-out rows) | {len(X_test):,} | {test_groups} |

| Test class | Rows |
|---|---:|
| Benign | {int(y_test.value_counts().get(0, 0)):,} |
| Attack | {int(y_test.value_counts().get(1, 0)):,} |

## Random Forest and XGBoost results

{results_df.to_markdown(index=False)}

![Class-wise F1 on grouped held-out captures](../figures/01_ml_model_comparison.png)

![XGBoost normalized confusion matrix](../figures/04_confusion_matrix.png)

## Interpretation

The test set contains only {int(y_test.value_counts().get(0, 0))} benign rows
against {int(y_test.value_counts().get(1, 0)):,} attack rows. Consequently,
accuracy rounds to nearly 100% even while the models misclassify benign traffic.
In this run, Random Forest benign F1 is
{results_df.loc[results_df["Model"] == "Random Forest (Grouped)", "Test F1 (Benign)"].iloc[0]:.4f}
and XGBoost benign F1 is
{results_df.loc[results_df["Model"] == "XGBoost (Grouped)", "Test F1 (Benign)"].iloc[0]:.4f}.
These are the relevant caveats—not evidence of a perfect detector.

The small benign test count makes these estimates unstable. Collect more benign
captures and evaluate across multiple capture-level splits before claiming
robust generalization. A small train/test accuracy gap alone does not establish
that overfitting is absent.
"""
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as report_file:
        report_file.write(report)

    print("\n" + "="*50)
    print("SESSION-AWARE (GROUPED) ML EVALUATION COMPLETE")
    print(results_df.to_string(index=False))
    print(f"\nGrouped results saved to: {os.path.join(RESULTS_DIR, 'ml_grouped_results.csv')}")
    print(f"Grouped confusion matrices saved to: {os.path.join(RESULTS_DIR, 'ml_grouped_confusion_matrices.csv')}")
    print(f"Grouped overfitting report saved to: {REPORT_PATH}")

if __name__ == "__main__":
    run_grouped_ml()