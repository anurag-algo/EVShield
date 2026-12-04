import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

RESULTS_DIR = os.path.join("..", "results")
FIGURES_DIR = os.path.join("..", "figures")

os.makedirs(FIGURES_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")

# 1. Classical ML Benchmarks Plot
def plot_ml_results():
    path = os.path.join(RESULTS_DIR, "ml_grouped_results.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        required = {"Test F1 (Benign)", "Test F1 (Attack)", "Test Macro-F1"}
        if not required.issubset(df.columns):
            print("Skipped grouped Phase 2 plot: class-level test metrics are missing.")
            return

        plot_df = df.melt(
            id_vars="Model",
            value_vars=["Test F1 (Benign)", "Test F1 (Attack)"],
            var_name="Metric",
            value_name="Score",
        )
        plt.figure(figsize=(10, 6))
        ax = sns.barplot(x="Score", y="Model", hue="Metric", data=plot_df, palette="viridis")
        plt.title("Random Forest vs XGBoost: Capture-Held-Out F1", fontsize=14, fontweight='bold')
        plt.xlim(0, 1.12)
        ax.set_ylabel("Model")
        ax.set_xlabel("F1 score (higher is better)")
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", padding=3, fontsize=10)
        ax.legend(title="Class metric", loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
        support = ""
        confusion_path = os.path.join(RESULTS_DIR, "ml_grouped_confusion_matrices.csv")
        if os.path.exists(confusion_path):
            confusion_df = pd.read_csv(confusion_path)
            xgb_row = confusion_df[confusion_df["Model"] == "XGBoost (Grouped)"]
            if not xgb_row.empty:
                benign_support = int(xgb_row.iloc[0]["True Negative"] + xgb_row.iloc[0]["False Positive"])
                support = f"Only {benign_support} benign test rows\nScores are unstable"
        ax.text(
            0.99,
            0.98,
            support,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
        )
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, "01_ml_model_comparison.png"), dpi=300)
        plt.close()
        print("Saved: figures/01_ml_model_comparison.png")

# 2. Multi-Modal Fusion Ablation Plot (F1 - F7)
def plot_multimodal_results():
    path = os.path.join(RESULTS_DIR, "phase5_multimodal_results.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        plt.figure(figsize=(12, 6))
        ax = sns.barplot(x="Macro-F1", y="Configuration", data=df, hue="Configuration", palette="magma", legend=False)
        plt.title("Phase 5: Multi-Modal Fusion Ablation (F1 to F7)", fontsize=14, fontweight='bold')
        plt.xlim(0.95, 1.005)
        for p in ax.patches:
            width = p.get_width()
            ax.annotate(f"{width:.4f}", (width, p.get_y() + p.get_height() / 2.),
                        ha='left', va='center', xytext=(5, 0), textcoords='offset points')
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, "02_multimodal_ablation.png"), dpi=300)
        plt.close()
        print("Saved: figures/02_multimodal_ablation.png")

# 3. Lightweight Feature Trade-off Plot
def plot_lightweight_tradeoff():
    path = os.path.join(RESULTS_DIR, "phase6_lightweight_results.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        fig, ax1 = plt.subplots(figsize=(9, 5))

        color = 'tab:blue'
        ax1.set_xlabel('Features Used', fontweight='bold')
        ax1.set_ylabel('Model Size (KB)', color=color, fontweight='bold')
        ax1.plot(df['Features Used'], df['Estimated Size (KB)'], color=color, marker='o', linewidth=2, label='Model Size (KB)')
        ax1.tick_params(axis='y', labelcolor=color)

        ax2 = ax1.twinx()
        color = 'tab:red'
        ax2.set_ylabel('Latency (ms/sample)', color=color, fontweight='bold')
        ax2.plot(df['Features Used'], df['Latency (ms/sample)'], color=color, marker='s', linestyle='--', linewidth=2, label='Latency')
        ax2.tick_params(axis='y', labelcolor=color)

        plt.title("Phase 6: Lightweight Model Optimization (Size vs Latency)", fontsize=14, fontweight='bold')
        fig.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, "03_lightweight_tradeoff.png"), dpi=300)
        plt.close()
        print("Saved: figures/03_lightweight_tradeoff.png")

# 4. Confusion Matrix Heatmap
def plot_confusion_matrix():
    path = os.path.join(RESULTS_DIR, "ml_grouped_confusion_matrices.csv")
    if not os.path.exists(path):
        print("Skipped confusion matrix: run Phase 2 evaluation to create real test predictions.")
        return

    df = pd.read_csv(path)
    selected = df[df["Model"] == "XGBoost (Grouped)"]
    if selected.empty:
        selected = df[df["Model"] == "Random Forest (Grouped)"]
    if selected.empty:
        print("Skipped confusion matrix: no Random Forest or XGBoost results were saved.")
        return
    row = selected.iloc[0]
    cm = np.array([
        [row["True Negative"], row["False Positive"]],
        [row["False Negative"], row["True Positive"]],
    ], dtype=int)
    row_totals = cm.sum(axis=1, keepdims=True)
    normalized_cm = np.divide(cm, row_totals, out=np.zeros_like(cm, dtype=float), where=row_totals != 0)
    labels = np.array([
        [f"{value:.2%}\n(n={count:,})" for value, count in zip(norm_row, count_row)]
        for norm_row, count_row in zip(normalized_cm, cm)
    ])
    plt.figure(figsize=(7, 5))
    sns.heatmap(normalized_cm, annot=labels, fmt='', cmap='Blues', vmin=0, vmax=1,
                xticklabels=['Benign', 'Attack'], yticklabels=['Benign', 'Attack'],
                cbar_kws={"label": "Share within actual class"})
    plt.title(f"Capture-Held-Out: {selected.iloc[0]['Model']}", fontsize=14, fontweight='bold')
    plt.xlabel("Predicted Label", fontweight='bold')
    plt.ylabel("True Label", fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "04_confusion_matrix.png"), dpi=300)
    plt.close()
    print("Saved: figures/04_confusion_matrix.png")

if __name__ == "__main__":
    plot_ml_results()
    plot_multimodal_results()
    plot_lightweight_tradeoff()
    plot_confusion_matrix()
    print("\nAll performance plots generated in 'EVShield/figures/' folder!")