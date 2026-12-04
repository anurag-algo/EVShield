import os
import time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier

PROCESSED_DATA_PATH = os.path.join("..", "data", "processed", "network_clean.csv")
RESULTS_DIR = os.path.join("..", "results")

def run_lightweight_ablation():
    print("=== PHASE 6: LIGHTWEIGHT MODEL OPTIMIZATION (FEATURE SELECTION) ===")
    
    # Load clean network features
    df = pd.read_csv(PROCESSED_DATA_PATH)
    X = df.drop(columns=['binary_label', 'target_label', 'file_id'], errors='ignore').select_dtypes(include=[np.number])
    y = df['binary_label']

    # Subsample 100k for rapid feature ablation
    X_sample, _, y_sample, _ = train_test_split(X, y, train_size=100000, stratify=y, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X_sample, y_sample, test_size=0.2, stratify=y_sample, random_state=42)

    # 1. Calculate Feature Importance baseline
    print("Calculating Random Forest feature importances...")
    base_rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    base_rf.fit(X_train, y_train)
    importances = base_rf.feature_importances_
    
    sorted_indices = np.argsort(importances)[::-1]
    top_k_counts = [X_train.shape[1], 50, 30, 20, 10]
    
    ablation_results = []
    print("\nBenchmarking Lightweight Feature Subsets...\n" + "="*60)

    for k in top_k_counts:
        if k > X_train.shape[1]:
            continue
            
        selected_cols = sorted_indices[:k]
        X_tr_k = X_train.iloc[:, selected_cols]
        X_te_k = X_test.iloc[:, selected_cols]

        # Fit Lightweight Model
        light_model = RandomForestClassifier(n_estimators=30, max_depth=10, random_state=42, n_jobs=-1)
        
        start_time = time.time()
        light_model.fit(X_tr_k, y_train)
        preds = light_model.predict(X_te_k)
        
        latency_ms = round((time.time() - start_time) * 1000 / len(X_te_k), 5)
        
        # Estimate lightweight model size in KB
        model_size_kb = round((k * 30 * 10 * 8) / 1024, 2)

        acc = accuracy_score(y_test, preds)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)

        ablation_results.append({
            "Features Used": f"Top {k}" if k != X_train.shape[1] else "All Features",
            "Num Features": k,
            "Accuracy": round(acc, 4),
            "Recall": round(rec, 4),
            "Macro-F1": round(f1, 4),
            "Estimated Size (KB)": model_size_kb,
            "Latency (ms/sample)": latency_ms
        })

    results_df = pd.DataFrame(ablation_results)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_csv = os.path.join(RESULTS_DIR, "phase6_lightweight_results.csv")
    results_df.to_csv(out_csv, index=False)

    print("PHASE 6 LIGHTWEIGHT OPTIMIZATION COMPLETE")
    print("="*60)
    print(results_df.to_string(index=False))
    print(f"\nResults saved to: {out_csv}")

if __name__ == "__main__":
    run_lightweight_ablation()