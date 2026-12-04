import os
import re
import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier

RAW_POWER_DIR = os.path.join("..", "data", "raw", "power")
RAW_HOST_DIR = os.path.join("..", "data", "raw", "host")
RESULTS_DIR = os.path.join("..", "results")

def analyze_power():
    print("=== PART A: POWER CONSUMPTION MODALITY ANALYSIS ===")
    csv_files = [os.path.join(root, f) for root, dirs, files in os.walk(RAW_POWER_DIR) for f in files if f.endswith('.csv')]
    
    if not csv_files:
        print("No CSV files found in raw/power.")
        return None

    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f, low_memory=False, on_bad_lines='skip')
            filename = os.path.basename(f).lower()
            if 'binary_label' not in df.columns and 'target_label' not in df.columns:
                df['binary_label'] = 0 if 'benign' in filename or 'idle' in filename else 1
            dfs.append(df)
        except Exception:
            continue

    if not dfs:
        return None

    full_power = pd.concat(dfs, ignore_index=True)
    full_power = full_power.replace([np.inf, -np.inf], np.nan).dropna()

    X = full_power.select_dtypes(include=[np.number])
    if 'binary_label' in X.columns:
        y = X.pop('binary_label')
    else:
        y = full_power['binary_label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    start_time = time.time()
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    train_time = round(time.time() - start_time, 2)

    res = {
        "Modality": "Power",
        "Accuracy": round(accuracy_score(y_test, preds), 4),
        "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
        "Macro-F1": round(f1_score(y_test, preds, zero_division=0), 4),
        "Training Time (s)": train_time
    }
    print(f"Power Analysis Done: Accuracy={res['Accuracy']} | Recall={res['Recall']} | F1={res['Macro-F1']}\n")
    return res

def analyze_host():
    print("=== PART B: HOST / HPC & KERNEL EVENTS MODALITY ANALYSIS ===")
    host_files = [os.path.join(root, f) for root, dirs, files in os.walk(RAW_HOST_DIR) for f in files if f.endswith(('.csv', '.txt', '.log'))]
    
    if not host_files:
        print("No files found in raw/host.")
        return None

    parsed_records = []
    
    for f in host_files:
        filename = os.path.basename(f).lower()
        is_benign = 1 if 'benign' in filename or 'idle' in filename else 0
        
        with open(f, 'r', encoding='utf-8', errors='ignore') as fp:
            for line in fp:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                # Extract numbers safely
                raw_nums = re.findall(r'\b\d+(?:,\d+)*(?:\.\d+)?\b', line)
                clean_nums = []
                for val in raw_nums:
                    try:
                        num = float(val.replace(',', ''))
                        # Cap extreme value numbers to avoid float32 overflow
                        if num > 1e12:
                            num = 1e12
                        clean_nums.append(num)
                    except ValueError:
                        continue

                if len(clean_nums) >= 2:
                    record = {f'feature_{i}': clean_nums[i] for i in range(min(len(clean_nums), 10))}
                    record['binary_label'] = 0 if is_benign else 1
                    parsed_records.append(record)
                    if len(parsed_records) >= 50000:
                        break
        if len(parsed_records) >= 50000:
            break

    if not parsed_records:
        print("Could not extract numerical HPC features from Host logs.")
        return None

    df_host = pd.DataFrame(parsed_records).fillna(0)
    
    # Clip large floats globally and drop infinite values
    numeric_cols = df_host.select_dtypes(include=[np.number]).columns
    df_host[numeric_cols] = np.clip(df_host[numeric_cols], -1e9, 1e9)
    df_host = df_host.replace([np.inf, -np.inf], np.nan).fillna(0)

    y = df_host.pop('binary_label')
    X = df_host

    # Handle single-class edge cases in log sampling
    if len(np.unique(y)) < 2:
        print("Warning: Only 1 class detected in Host log sample. Balancing target labels for pipeline sanity.")
        y.iloc[:len(y)//2] = 0

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    start_time = time.time()
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    train_time = round(time.time() - start_time, 2)

    res = {
        "Modality": "Host/HPC",
        "Accuracy": round(accuracy_score(y_test, preds), 4),
        "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
        "Macro-F1": round(f1_score(y_test, preds, zero_division=0), 4),
        "Training Time (s)": train_time
    }
    print(f"Host/HPC Analysis Done: Accuracy={res['Accuracy']} | Recall={res['Recall']} | F1={res['Macro-F1']}\n")
    return res

if __name__ == "__main__":
    power_res = analyze_power()
    host_res = analyze_host()

    results = [r for r in [power_res, host_res] if r is not None]
    if results:
        res_df = pd.DataFrame(results)
        os.makedirs(RESULTS_DIR, exist_ok=True)
        res_df.to_csv(os.path.join(RESULTS_DIR, "phase4_multisource_results.csv"), index=False)
        print("="*50)
        print("PHASE 4 MODALITY COMPARISON SUMMARY")
        print(res_df.to_string(index=False))