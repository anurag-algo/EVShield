import os
import time

def run_master_pipeline():
    print("="*60)
    print("      EVShield: END-TO-END PROJECT PIPELINE EXECUTION      ")
    print("="*60)
    
    scripts = [
        ("Phase 1: Dataset Inventory", "01_dataset_inventory.py"),
        ("Phase 1: Dataset Audit", "02_dataset_audit.py"),
        ("Phase 1: Data Cleaning", "04_clean_network.py"),
        ("Phase 2: Classical ML Baselines", "05_train_ml.py"),
        ("Phase 2: Session-Aware Evaluation", "06_train_ml_grouped.py"),
        ("Phase 3: Deep Learning Benchmark", "07_train_dl.py"),
        ("Phase 4: Power & Host/HPC Analysis", "08_power_host_analysis.py"),
        ("Phase 5: Multi-Modal Fusion Model", "09_multimodal_fusion.py"),
        ("Phase 6: Lightweight Model Optimization", "10_lightweight_optimization.py")
    ]

    start_total = time.time()
    for name, script in scripts:
        print(f"\n[EXECUTING] {name} ({script})...")
        status = os.system(f"python {script}")
        if status != 0:
            print(f"Pipeline stopped: Failure in {script}")
            return
            
    total_time = round(time.time() - start_total, 2)
    print("\n" + "="*60)
    print(f"ALL PHASES COMPLETED SUCCESSFULLY IN {total_time} SECONDS!")
    print("All final results and reports saved in EVShield/results/")
    print("="*60)

if __name__ == "__main__":
    run_master_pipeline()