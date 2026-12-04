import os
import pandas as pd

# Define paths relative to EVShield root directory
RAW_DATA_DIR = os.path.join("..", "data", "raw")
METADATA_DIR = os.path.join("..", "data", "metadata")

def scan_dataset():
    inventory = []
    
    if not os.path.exists(RAW_DATA_DIR):
        print(f"Error: Path '{RAW_DATA_DIR}' does not exist. Please check your folder location.")
        return

    # Scan the raw data folder tree
    for root, dirs, files in os.walk(RAW_DATA_DIR):
        for file in files:
            file_path = os.path.join(root, file)
            file_ext = os.path.splitext(file)[1].lower()
            file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
            
            # Map files to their respective modalities based on path
            modality = "unknown"
            if "network" in root.lower():
                modality = "network"
            elif "power" in root.lower():
                modality = "power"
            elif "host" in root.lower():
                modality = "host"

            inventory.append({
                "file_name": file,
                "modality": modality,
                "format": file_ext,
                "size_mb": round(file_size_mb, 2),
                "relative_path": file_path
            })

    # Save summary to metadata directory
    os.makedirs(METADATA_DIR, exist_ok=True)
    df = pd.DataFrame(inventory)
    
    if df.empty:
        print("Warning: No files were found in 'data/raw/'. Did you extract the zip files there?")
        return

    output_file = os.path.join(METADATA_DIR, "dataset_inventory.csv")
    df.to_csv(output_file, index=False)
    
    print(f"Inventory completed! Found {len(df)} files.")
    print(f"Saved result to: {output_file}\n")
    print("Summary Breakdown by Modality & Format:")
    print(df.groupby(["modality", "format"]).size())

if __name__ == "__main__":
    scan_dataset()
    