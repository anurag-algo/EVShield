import os
import pandas as pd

RESULTS_DIR = os.path.join("..", "results")
REPORT_DIR = os.path.join("..", "report")

os.makedirs(REPORT_DIR, exist_ok=True)

def generate_markdown_report():
    report_content = """# EVShield: Multi-Modal EV Charger Attack Detection System
## Executive Project & Benchmark Report

---

### 1. Executive Summary
EVShield is a multi-modal intrusion detection framework designed for Electric Vehicle Supply Equipment (EVSE). It captures and analyzes telemetry across three distinct physical and computational layers: Network Flows, Power Consumption, and Host/HPC Event Logs.

---

"""
    grouped_csv = os.path.join(RESULTS_DIR, "ml_grouped_results.csv")
    if os.path.exists(grouped_csv):
        grouped_df = pd.read_csv(grouped_csv)
        report_content += "### 2. Phase 2: Random Forest and XGBoost — Capture-Held-Out Results\n"
        report_content += (
            "> **Read this instead of overall accuracy:** the held-out test has "
            f"{int(grouped_df['Test Benign Rows'].iloc[0])} benign rows and "
            f"{int(grouped_df['Test Attack Rows'].iloc[0]):,} attack rows. That "
            "imbalance makes overall accuracy look almost perfect even when "
            "benign detection is substantially weaker. The entire source capture "
            "is held out; IDs and absolute timestamps are excluded as features.\n\n"
        )
        report_columns = [
            "Model",
            "Test F1 (Benign)",
            "Test F1 (Attack)",
            "Test Macro-F1",
            "Test Recall (Benign)",
            "Test Recall (Attack)",
            "Accuracy Gap",
        ]
        report_content += grouped_df[report_columns].to_markdown(index=False) + "\n\n"
        report_content += (
            "![Capture-held-out class F1](../figures/01_ml_model_comparison.png)\n\n"
            "![XGBoost class-normalized confusion matrix](../figures/04_confusion_matrix.png)\n\n"
            "The grouped run is the primary Phase 2 result. Its smaller "
            "training sample is not a second independent test. See "
            "[Overfitting Analysis](./Overfitting_Analysis.md) for counts, "
            "metrics, and limitations.\n\n"
        )
    else:
        ml_csv = os.path.join(RESULTS_DIR, "ml_results.csv")
        if os.path.exists(ml_csv):
            report_content += "### 2. Phase 2: Classical Machine Learning Baselines\n"
            report_content += (
                "> **Legacy results:** No grouped capture-level metrics were found. "
                "Do not interpret row-split accuracy as performance on unseen captures.\n\n"
            )
            report_content += pd.read_csv(ml_csv).to_markdown(index=False) + "\n\n"

    report_content += "### 3. Phase 3: Deep Learning Benchmarks\n"
    report_content += "> **Legacy baseline:** These saved results have not been rerun with source-file holdout evaluation.\n\n"
    # Load DL Results
    dl_csv = os.path.join(RESULTS_DIR, "dl_results.csv")
    if os.path.exists(dl_csv):
        df_dl = pd.read_csv(dl_csv)
        report_content += df_dl.to_markdown(index=False) + "\n\n"

    report_content += "### 4. Phase 4: Multi-Source Modality Analysis\n"
    report_content += "> **Legacy baseline:** These saved results have not been rerun with source-file holdout evaluation.\n\n"
    # Load Phase 4 Results
    p4_csv = os.path.join(RESULTS_DIR, "phase4_multisource_results.csv")
    if os.path.exists(p4_csv):
        df_p4 = pd.read_csv(p4_csv)
        report_content += df_p4.to_markdown(index=False) + "\n\n"

    report_content += "### 5. Phase 5: Multi-Modal Decision Fusion Ablation\n"
    # Load Phase 5 Results
    p5_csv = os.path.join(RESULTS_DIR, "phase5_multimodal_results.csv")
    if os.path.exists(p5_csv):
        df_p5 = pd.read_csv(p5_csv)
        report_content += (
            "> **Simulation results:** Phase 5 generates synthetic probability "
            "predictions. These are illustrative and are not measurements from "
            "held-out EVSE capture data.\n\n"
        )
        report_content += df_p5.to_markdown(index=False) + "\n\n"
        report_content += "![Illustrative multi-modal ablation](../figures/02_multimodal_ablation.png)\n\n"

    report_content += "### 6. Phase 6: Lightweight Edge Hardware Optimization\n"
    report_content += "> **Legacy baseline:** These saved results have not been rerun with source-file holdout evaluation.\n\n"
    # Load Phase 6 Results
    p6_csv = os.path.join(RESULTS_DIR, "phase6_lightweight_results.csv")
    if os.path.exists(p6_csv):
        df_p6 = pd.read_csv(p6_csv)
        report_content += df_p6.to_markdown(index=False) + "\n\n"
        report_content += "![Lightweight model size and latency](../figures/03_lightweight_tradeoff.png)\n\n"

    report_path = os.path.join(REPORT_DIR, "EVShield_Executive_Report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"Executive Report generated successfully at: {report_path}")

if __name__ == "__main__":
    generate_markdown_report()