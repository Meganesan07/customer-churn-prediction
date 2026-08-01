"""
Data Preprocessing Pipeline
Cleans, encodes, scales and splits the churn dataset.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH     = os.path.join(ROOT, "data", "raw", "telco_churn.csv")
PROC_DIR     = os.path.join(ROOT, "data", "processed")
MODELS_DIR   = os.path.join(ROOT, "models")

os.makedirs(PROC_DIR,   exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ─── Column groups ────────────────────────────────────────────────────────────
TARGET_COL   = "Churn"
DROP_COLS    = ["customerID"]
BINARY_COLS  = [
    "gender", "Partner", "Dependents", "PhoneService",
    "PaperlessBilling", TARGET_COL
]
MULTI_CAT    = [
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaymentMethod"
]
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[✓] Loaded {len(df):,} rows × {df.shape[1]} columns")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix missing values and type issues."""
    df = df.copy()

    # TotalCharges: convert blanks → NaN → numeric → fill with median
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    median_tc = df["TotalCharges"].median()
    df["TotalCharges"].fillna(median_tc, inplace=True)

    # Drop irrelevant columns
    df.drop(columns=DROP_COLS, errors="ignore", inplace=True)

    # Binary: Yes/No and gender → 0/1
    binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = df[col].map(binary_map).astype(int)

    print(f"[✓] Cleaned — missing values: {df.isnull().sum().sum()}")
    return df


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features."""
    df = df.copy()

    # Charges per month tenure ratio
    df["charges_per_tenure"]   = (df["MonthlyCharges"] / (df["tenure"] + 1)).round(4)

    # Services count (online security, backup, device protection, tech support, tv, movies)
    service_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                    "TechSupport", "StreamingTV", "StreamingMovies"]
    # Already one-hot encoded later — count "Yes" in raw (handle before encoding)
    # We work on the OHE'd version later; add num_services placeholder post-OHE

    print("[✓] Feature engineering complete")
    return df


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode multi-category columns."""
    df = pd.get_dummies(df, columns=MULTI_CAT, drop_first=False)
    # Convert boolean columns to int
    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)
    print(f"[✓] Encoded — shape: {df.shape}")
    return df


def scale_and_split(df: pd.DataFrame):
    """Scale numerics, split 80/20, save artefacts."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    # Identify numeric columns present in X
    num_cols = [c for c in NUMERIC_COLS + ["charges_per_tenure"] if c in X.columns]

    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"[✓] Train: {len(X_train):,} | Test: {len(X_test):,} | Churn rate train: {y_train.mean():.1%}")

    # Save
    X_train.to_csv(os.path.join(PROC_DIR, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(PROC_DIR,  "X_test.csv"),  index=False)
    y_train.to_csv(os.path.join(PROC_DIR, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(PROC_DIR,  "y_test.csv"),  index=False)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    # Save feature names for dashboard
    joblib.dump(list(X.columns), os.path.join(MODELS_DIR, "feature_names.pkl"))

    print("[✓] Processed data + scaler saved")
    return X_train, X_test, y_train, y_test, scaler


def run_pipeline(raw_path: str = RAW_PATH):
    df = load_raw(raw_path)
    df = clean(df)
    df = feature_engineer(df)
    df = encode(df)
    return scale_and_split(df)


if __name__ == "__main__":
    run_pipeline()
