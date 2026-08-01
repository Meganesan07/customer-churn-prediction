"""
Power BI Export Utility
Generates Power BI-ready CSV files and a setup guide.
"""

import os
import pandas as pd
import numpy as np
import joblib

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR   = os.path.join(ROOT, "data", "processed")
MODELS_DIR = os.path.join(ROOT, "models")
EXPORT_DIR = os.path.join(ROOT, "powerbi_export")
os.makedirs(EXPORT_DIR, exist_ok=True)

RAW_PATH = os.path.join(ROOT, "data", "raw", "telco_churn.csv")


def export_for_powerbi():
    print("[📊] Generating Power BI export files …")

    # ── 1. Raw dataset (cleaned) ──────────────────────────────────────────
    raw = pd.read_csv(RAW_PATH)
    raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce")
    raw["TotalCharges"].fillna(raw["TotalCharges"].median(), inplace=True)
    raw["ChurnBinary"] = (raw["Churn"] == "Yes").astype(int)
    raw.to_csv(os.path.join(EXPORT_DIR, "01_customers_raw.csv"), index=False)
    print("    [✓] 01_customers_raw.csv")

    # ── 2. Churn by Contract ──────────────────────────────────────────────
    by_contract = raw.groupby("Contract").agg(
        TotalCustomers=("customerID", "count"),
        ChurnCount=("ChurnBinary", "sum"),
    ).reset_index()
    by_contract["ChurnRate"] = (by_contract["ChurnCount"] / by_contract["TotalCustomers"] * 100).round(2)
    by_contract.to_csv(os.path.join(EXPORT_DIR, "02_churn_by_contract.csv"), index=False)
    print("    [✓] 02_churn_by_contract.csv")

    # ── 3. Churn by Payment Method ────────────────────────────────────────
    by_payment = raw.groupby("PaymentMethod").agg(
        TotalCustomers=("customerID", "count"),
        ChurnCount=("ChurnBinary", "sum"),
    ).reset_index()
    by_payment["ChurnRate"] = (by_payment["ChurnCount"] / by_payment["TotalCustomers"] * 100).round(2)
    by_payment.to_csv(os.path.join(EXPORT_DIR, "03_churn_by_payment.csv"), index=False)
    print("    [✓] 03_churn_by_payment.csv")

    # ── 4. Churn by Internet Service ─────────────────────────────────────
    by_internet = raw.groupby("InternetService").agg(
        TotalCustomers=("customerID", "count"),
        ChurnCount=("ChurnBinary", "sum"),
    ).reset_index()
    by_internet["ChurnRate"] = (by_internet["ChurnCount"] / by_internet["TotalCustomers"] * 100).round(2)
    by_internet.to_csv(os.path.join(EXPORT_DIR, "04_churn_by_internet.csv"), index=False)
    print("    [✓] 04_churn_by_internet.csv")

    # ── 5. Churn by Senior Citizen ────────────────────────────────────────
    by_senior = raw.groupby("SeniorCitizen").agg(
        TotalCustomers=("customerID", "count"),
        ChurnCount=("ChurnBinary", "sum"),
    ).reset_index()
    by_senior["SeniorLabel"] = by_senior["SeniorCitizen"].map({0: "Non-Senior", 1: "Senior"})
    by_senior["ChurnRate"] = (by_senior["ChurnCount"] / by_senior["TotalCustomers"] * 100).round(2)
    by_senior.to_csv(os.path.join(EXPORT_DIR, "05_churn_by_senior.csv"), index=False)
    print("    [✓] 05_churn_by_senior.csv")

    # ── 6. Tenure Buckets ─────────────────────────────────────────────────
    raw["TenureBucket"] = pd.cut(raw["tenure"],
                                  bins=[0, 12, 24, 36, 48, 60, 72],
                                  labels=["0-12m", "13-24m", "25-36m",
                                          "37-48m", "49-60m", "61-72m"])
    by_tenure = raw.groupby("TenureBucket", observed=True).agg(
        TotalCustomers=("customerID", "count"),
        ChurnCount=("ChurnBinary", "sum"),
        AvgMonthlyCharges=("MonthlyCharges", "mean"),
    ).reset_index()
    by_tenure["ChurnRate"] = (by_tenure["ChurnCount"] / by_tenure["TotalCustomers"] * 100).round(2)
    by_tenure["AvgMonthlyCharges"] = by_tenure["AvgMonthlyCharges"].round(2)
    by_tenure.to_csv(os.path.join(EXPORT_DIR, "06_churn_by_tenure_bucket.csv"), index=False)
    print("    [✓] 06_churn_by_tenure_bucket.csv")

    # ── 7. ML Predictions on Test Set ─────────────────────────────────────
    try:
        rf  = joblib.load(os.path.join(MODELS_DIR, "random_forest_model.pkl"))
        xgb = joblib.load(os.path.join(MODELS_DIR, "xgboost_model.pkl"))
        X_test = pd.read_csv(os.path.join(PROC_DIR, "X_test.csv"))
        y_test = pd.read_csv(os.path.join(PROC_DIR, "y_test.csv")).squeeze()

        pred_df = X_test.copy()
        pred_df["ActualChurn"]        = y_test.values
        pred_df["RF_Prediction"]      = rf.predict(X_test)
        pred_df["RF_Probability"]     = rf.predict_proba(X_test)[:, 1].round(4)
        pred_df["XGB_Prediction"]     = xgb.predict(X_test)
        pred_df["XGB_Probability"]    = xgb.predict_proba(X_test)[:, 1].round(4)

        # Keep only key columns for Power BI readability
        keep = ["tenure", "MonthlyCharges", "ActualChurn",
                "RF_Prediction", "RF_Probability",
                "XGB_Prediction", "XGB_Probability"]
        keep = [c for c in keep if c in pred_df.columns]
        pred_df[keep].to_csv(os.path.join(EXPORT_DIR, "07_model_predictions.csv"), index=False)
        print("    [✓] 07_model_predictions.csv")
    except FileNotFoundError:
        print("    [!] Models not trained yet — skipping predictions export.")

    # ── 8. Power BI Setup Guide ───────────────────────────────────────────
    guide = """# Power BI Setup Guide — Customer Churn Prediction
======================================================

## Step 1: Open Power BI Desktop
Download from: https://powerbi.microsoft.com/desktop

## Step 2: Import CSV Files
1. Click "Get Data" → "Text/CSV"
2. Import all CSV files from this folder (powerbi_export/)
3. Load each file as a separate table

## Step 3: Recommended Visuals

### Page 1 — Overview Dashboard
- KPI Card: Total Customers (COUNT of 01_customers_raw[customerID])
- KPI Card: Churn Rate (AVG of 01_customers_raw[ChurnBinary] * 100%)
- Donut Chart: Churn vs No-Churn (01_customers_raw[Churn])

### Page 2 — Churn Analysis
- Bar Chart: ChurnRate by Contract (02_churn_by_contract)
- Bar Chart: ChurnRate by PaymentMethod (03_churn_by_payment)
- Line/Bar Chart: ChurnRate by TenureBucket (06_churn_by_tenure_bucket)
- Bar Chart: ChurnRate by InternetService (04_churn_by_internet)
- Pie/Bar: Senior vs Non-Senior churn (05_churn_by_senior)

### Page 3 — ML Predictions
- Scatter Plot: RF_Probability vs XGB_Probability (07_model_predictions)
- Bar Chart: Prediction accuracy by ActualChurn group

## Step 4: Apply Colour Theme
Recommended: Dark theme
Go to View → Themes → Import Theme → Choose a dark JSON theme

## Tips
- Use slicers on Contract, PaymentMethod, SeniorCitizen for interactivity
- Set MonthlyCharges as a continuous axis for distribution analysis
- Use conditional formatting to highlight high-churn risk segments (>60% probability)

Generated by: Customer Churn Prediction ML Project
"""
    with open(os.path.join(EXPORT_DIR, "POWERBI_SETUP_GUIDE.md"), "w", encoding='utf-8') as f:
        f.write(guide)
    print("    [✓] POWERBI_SETUP_GUIDE.md")

    print(f"\n[✓] All Power BI export files saved → {EXPORT_DIR}")
    print(f"    Import these CSVs into Power BI Desktop to build your report.")


if __name__ == "__main__":
    export_for_powerbi()
