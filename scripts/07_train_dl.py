import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

PROCESSED_DATA_PATH = os.path.join("..", "data", "processed", "network_clean.csv")
RESULTS_DIR = os.path.join("..", "results")
SAVED_MODELS_DIR = os.path.join("..", "models", "network_dl")

# 1. Architecture Definitions
class TabularDNN(nn.Module):
    def __init__(self, input_dim):
        super(TabularDNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

class Conv1DNet(nn.Module):
    def __init__(self, input_dim):
        super(Conv1DNet, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * (input_dim // 2), 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        x = x.unsqueeze(1) # Add channel dimension
        feat = self.conv(x)
        feat = feat.view(feat.size(0), -1)
        return self.fc(feat)

# 2. Training Execution
def train_dl_models():
    print("Loading network data for PyTorch Deep Learning benchmarking...")
    df = pd.read_csv(PROCESSED_DATA_PATH)
    
    # Subsample for DL benchmarking efficiency (100k records)
    X = df.drop(columns=['binary_label', 'target_label', 'file_id'], errors='ignore').select_dtypes(include=[np.number])
    y = df['binary_label']
    
    X_sample, _, y_sample, _ = train_test_split(X, y, train_size=100000, stratify=y, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X_sample, y_sample, test_size=0.2, stratify=y_sample, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    train_dataset = TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32), torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1))
    test_dataset = TensorDataset(torch.tensor(X_test_scaled, dtype=torch.float32), torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1))

    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    input_dim = X_train.shape[1]
    models = {
        "DNN": TabularDNN(input_dim),
        "1D-CNN": Conv1DNet(input_dim)
    }

    results = []
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

    for name, model in models.items():
        print(f"\nTraining {name} Deep Learning Model...")
        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        start_time = time.time()
        model.train()
        for epoch in range(5):  # 5 fast epochs
            for bx, by in train_loader:
                optimizer.zero_grad()
                out = model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

        train_time = round(time.time() - start_time, 2)

        # Evaluation
        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for bx, by in test_loader:
                out = model(bx)
                preds.extend((out > 0.5).numpy().astype(int))
                targets.extend(by.numpy().astype(int))

        acc = accuracy_score(targets, preds)
        rec = recall_score(targets, preds, zero_division=0)
        f1 = f1_score(targets, preds, zero_division=0)

        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Recall": round(rec, 4),
            "Macro-F1": round(f1, 4),
            "Training Time (s)": train_time
        })

        torch.save(model.state_dict(), os.path.join(SAVED_MODELS_DIR, f"{name.lower().replace('-','_')}.pth"))
        print(f"Done in {train_time}s | Accuracy: {acc:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")

    results_df = pd.DataFrame(results)
    results_csv = os.path.join(RESULTS_DIR, "dl_results.csv")
    results_df.to_csv(results_csv, index=False)
    
    print("\n" + "="*50)
    print("PHASE 3 DEEP LEARNING BENCHMARK COMPLETE")
    print(results_df.to_string(index=False))

if __name__ == "__main__":
    train_dl_models()