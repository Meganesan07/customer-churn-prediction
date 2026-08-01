"""
run.py — One-click entry point
Runs the full pipeline: generate data → preprocess → train models → export Power BI → launch dashboard
"""

import os
import sys
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "data"))

BANNER = """
╔══════════════════════════════════════════════════════╗
║        Customer Churn Prediction                     ║
╚══════════════════════════════════════════════════════╝
"""

def step(n: int, total: int, label: str):
    print(f"\n[{n}/{total}] {label}")
    print("─" * 56)


def main():
    print(BANNER)
    TOTAL = 5

    # ── Step 1: Generate Dataset ───────────────────────────────────────────
    step(1, TOTAL, "Generating synthetic Telco Churn dataset …")
    from data.generate_dataset import generate_churn_dataset
    raw_path = os.path.join(ROOT, "data", "raw", "telco_churn.csv")
    generate_churn_dataset(save_path=raw_path)

    # ── Step 2: Preprocess ─────────────────────────────────────────────────
    step(2, TOTAL, "Preprocessing data (clean → encode → scale → split) …")
    from src.data_preprocessing import run_pipeline
    run_pipeline(raw_path=raw_path)

    # ── Step 3: Train Models ───────────────────────────────────────────────
    step(3, TOTAL, "Training Random Forest + XGBoost (this may take ~2 min) …")
    from src.model_training import run_training
    run_training()

    # ── Step 4: Power BI Export ────────────────────────────────────────────
    step(4, TOTAL, "Generating Power BI export files …")
    from src.powerbi_export import export_for_powerbi
    export_for_powerbi()

    # ── Step 5: Launch Dashboard ───────────────────────────────────────────
    step(5, TOTAL, "Launching Streamlit Dashboard …")
    app_path = os.path.join(ROOT, "app", "streamlit_app.py")
    print(f"\n   Dashboard URL: http://localhost:8501")
    print(f"   Press Ctrl+C to stop the server\n")
    subprocess.run([sys.executable, "-m", "streamlit", "run", app_path], cwd=ROOT)


if __name__ == "__main__":
    main()
