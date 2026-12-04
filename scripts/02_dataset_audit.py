import os
import pandas as pd

RAW_DATA_DIR = os.path.join("..", "data", "raw")
RESULTS_DIR = os.path.join("..", "results")

def audit_network_data():
    network_dir = os.path.join(RAW_DATA_DIR, "network")
    
    if not os.path.exists(network_dir):
        print(f"Error: Path '{network_dir}' does not exist.")
        return

    csv_files = [os.path.join(root, file) 
                 for root, dirs, files in os.walk(network_dir) 
                 for file in files if file.endswith('.csv')]

    if not csv_files:
        print("No CSV files found in raw/network.")
        return

    total_records = 0
    label_counts = {}
    scenario_counts = {}

    print(f"Scanning {len(csv_files)} CSV file(s) for labels...\n")

    for file_path in csv_files:
        filename = os.path.basename(file_path).lower()
        
        # Load CSV suppressing dtype warnings
        df = pd.read_csv(file_path, low_memory=False)
        num_rows = len(df)
        total_records += num_rows
        
        # 1. Search for direct label columns
        label_col = None
        for col in df.columns:
            clean_col = col.strip().lower()
            if clean_col in ['label', 'attack', 'scenario', 'class']:
                label_col = col
                break
        
        if label_col:
            counts = df[label_col].value_counts().to_dict()
            for k, v in counts.items():
                label_counts[str(k)] = label_counts.get(str(k), 0) + v
        else:
            # 2. Fallback: Deduce class from file name if column doesn't exist
            if 'benign' in filename:
                label_counts['Benign'] = label_counts.get('Benign', 0) + num_rows
            elif any(atk in filename for atk in ['scan', 'syn', 'udp', 'icmp', 'flood', 'dos', 'backdoor', 'crypto']):
                label_counts['Attack'] = label_counts.get('Attack', 0) + num_rows
            else:
                label_counts['Unlabelled'] = label_counts.get('Unlabelled', 0) + num_rows

    print("=== DATASET AUDIT SUMMARY ===")
    print(f"Total Network Records: {total_records}")
    print("\nClass / Label Distribution:")
    for label, count in label_counts.items():
        print(f" - {label}: {count} records")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary_df = pd.DataFrame(list(label_counts.items()), columns=['Label', 'Count'])
    summary_df.to_csv(os.path.join(RESULTS_DIR, "class_distribution.csv"), index=False)
    print(f"\nAudit saved to: {os.path.join(RESULTS_DIR, 'class_distribution.csv')}")

if __name__ == "__main__":
    audit_network_data()