import os
import numpy as np
import pandas as pd

RAW_NETWORK_DIRS = (
    os.path.join("..", "data", "raw", "network"),
    os.path.join("..", "CICEVSE2024_Dataset", "Network Traffic"),
)
PROCESSED_DIR = os.path.join("..", "data", "processed")


UNKNOWN_LABELS = {"", "-", "na", "n/a", "nan", "none", "null", "unknown", "unlabelled", "unlabeled"}
BENIGN_LABELS = {"0", "0.0", "benign", "normal", "normal traffic", "clean", "no attack", "idle", "charging"}
ATTACK_MARKERS = (
    "attack", "malicious", "scan", "flood", "dos", "syn", "icmp",
    "fingerprint", "slowloris", "crypto", "fragmentation",
    "service-detection", "vulnerability",
)


def map_network_label(value):
    normalized = str(value).strip().lower()

    if normalized in UNKNOWN_LABELS:
        return np.nan
    if normalized in BENIGN_LABELS or "benign" in normalized or "normal" in normalized:
        return 0
    if normalized in {"1", "1.0"} or any(marker in normalized for marker in ATTACK_MARKERS):
        return 1

    raise ValueError(f"Unrecognized network label: {value!r}")


def infer_label_from_filename(filename):
    normalized = filename.lower()

    if "benign" in normalized:
        return "Benign"
    if any(marker in normalized for marker in ATTACK_MARKERS):
        return "Attack"
    return "Unlabelled"


def find_raw_network_dir():
    for candidate in RAW_NETWORK_DIRS:
        if os.path.isdir(candidate):
            for _, _, files in os.walk(candidate):
                if any(file.lower().endswith(".csv") for file in files):
                    return candidate
    return RAW_NETWORK_DIRS[0]


def clean_and_merge_network():
    raw_network_dir = find_raw_network_dir()
    if not os.path.isdir(raw_network_dir):
        print(f"Error: No network data directory found in {RAW_NETWORK_DIRS}.")
        return

    csv_files = sorted(
        os.path.join(root, file)
        for root, dirs, files in os.walk(raw_network_dir)
        for file in files if file.lower().endswith('.csv')
    )

    if not csv_files:
        print("No CSV files found to clean.")
        return

    cleaned_dfs = []
    dropped_unlabelled = 0
    print(f"Processing {len(csv_files)} CSV files from '{raw_network_dir}'...\n")

    for file_path in csv_files:
        filename = os.path.basename(file_path).lower()
        df = pd.read_csv(file_path, low_memory=False)
        df["file_id"] = os.path.relpath(file_path, raw_network_dir)

        # 1. Keep capture provenance so evaluation can hold out complete files.
        label_cols = [
            col for col in df.columns
            if col.strip().lower() in ['label', 'attack', 'scenario', 'class']
        ]

        if label_cols:
            label_col = label_cols[0]
            df['target_label'] = df[label_col].astype(str)
            df = df.drop(columns=label_cols)
        else:
            df['target_label'] = infer_label_from_filename(filename)

        # 2. Exclude unknown labels instead of silently turning them into attacks.
        df['binary_label'] = df['target_label'].map(map_network_label)
        dropped_unlabelled += int(df['binary_label'].isna().sum())
        df = df.dropna(subset=['binary_label'])
        if df.empty:
            continue

        # 3. Prevent Data Leakage: Drop IP, Port, MAC, and Timestamp metadata
        identifier_cols = {'id', 'expiration_id', 'tunnel_id'}
        leakage_cols = [
            'src_ip', 'dst_ip', 'source_ip', 'destination_ip',
            'src_port', 'dst_port', 'source_port', 'destination_port',
            'src_mac', 'dst_mac', 'timestamp', 'time_start', 'time_end',
            'first_seen_ms', 'last_seen_ms',
            'requested_server_name', 'client_fingerprint', 'server_fingerprint',
            'user_agent', 'content_type'
        ]
        
        cols_to_drop = [
            c for c in df.columns
            if c.strip().lower() in identifier_cols
            or any(leak in c.lower() for leak in leakage_cols)
        ]
        df = df.drop(columns=cols_to_drop, errors='ignore')

        cleaned_dfs.append(df)

    # Combine into single dataframe
    if not cleaned_dfs:
        raise ValueError("No labeled network records remain after filtering unknown labels.")

    full_df = pd.concat(cleaned_dfs, ignore_index=True)
    
    # 4. Clean Infinite and NaN values
    full_df = full_df.replace([np.inf, -np.inf], np.nan)
    full_df = full_df.dropna()

    # 5. Drop constant numerical features (zero variance)
    numeric_cols = full_df.select_dtypes(include=[np.number]).columns
    constant_cols = [col for col in numeric_cols if full_df[col].nunique() <= 1]
    full_df = full_df.drop(columns=constant_cols)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    output_csv = os.path.join(PROCESSED_DIR, "network_clean.csv")
    full_df.to_csv(output_csv, index=False)

    print("=== DATA CLEANING COMPLETE ===")
    print(f"Final Cleaned Records: {len(full_df)}")
    print(f"Unlabelled Records Excluded: {dropped_unlabelled}")
    print(f"Features Retained: {full_df.shape[1]}")
    print("\nCleaned Binary Distribution (0=Benign, 1=Attack):")
    print(full_df['binary_label'].value_counts())
    print(f"\nSaved dataset to: {output_csv}")

if __name__ == "__main__":
    clean_and_merge_network()