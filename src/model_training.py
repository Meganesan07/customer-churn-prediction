"""
Model Training
Trains Random Forest + XGBoost classifiers with GridSearchCV and saves models.
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR   = os.path.join(ROOT, "data", "processed")
MODELS_DIR = os.path.join(ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def load_data():
    X_train = pd.read_csv(os.path.join(PROC_DIR, "X_train.csv"))
    X_test  = pd.read_csv(os.path.join(PROC_DIR, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(PROC_DIR, "y_train.csv")).squeeze()
    y_test  = pd.read_csv(os.path.join(PROC_DIR, "y_test.csv")).squeeze()
    return X_train, X_test, y_train, y_test


# ─── Random Forest ─────────────────────────────────────────────────────────
def train_random_forest(X_train, y_train):
    print("\n[🌲] Training Random Forest Classifier …")
    t0 = time.time()

    param_grid = {
        "n_estimators" : [100, 200],
        "max_depth"    : [6, 10, None],
        "min_samples_split": [2, 5],
        "class_weight" : ["balanced"],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rf = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=0,
    )
    rf.fit(X_train, y_train)

    best_rf = rf.best_estimator_
    elapsed = time.time() - t0
    print(f"    Best params : {rf.best_params_}")
    print(f"    CV ROC-AUC  : {rf.best_score_:.4f}")
    print(f"    Time        : {elapsed:.1f}s")

    joblib.dump(best_rf, os.path.join(MODELS_DIR, "random_forest_model.pkl"))
    print("[✓] Random Forest saved → models/random_forest_model.pkl")
    return best_rf


# ─── XGBoost ───────────────────────────────────────────────────────────────
def train_xgboost(X_train, y_train):
    print("\n[⚡] Training XGBoost Classifier …")
    t0 = time.time()

    # Handle class imbalance
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos = neg / pos

    param_grid = {
        "n_estimators"  : [100, 200],
        "max_depth"     : [4, 6],
        "learning_rate" : [0.05, 0.10],
        "subsample"     : [0.8],
        "colsample_bytree": [0.8],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    xgb = GridSearchCV(
        XGBClassifier(
            use_label_encoder=False,
            eval_metric="logloss",
            scale_pos_weight=scale_pos,
            random_state=42,
            n_jobs=-1,
        ),
        param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=0,
    )
    xgb.fit(X_train, y_train)

    best_xgb = xgb.best_estimator_
    elapsed  = time.time() - t0
    print(f"    Best params : {xgb.best_params_}")
    print(f"    CV ROC-AUC  : {xgb.best_score_:.4f}")
    print(f"    Time        : {elapsed:.1f}s")

    joblib.dump(best_xgb, os.path.join(MODELS_DIR, "xgboost_model.pkl"))
    print("[✓] XGBoost saved → models/xgboost_model.pkl")
    return best_xgb


def evaluate_quick(model, name, X_test, y_test):
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc     = roc_auc_score(y_test, y_proba)
    print(f"\n── {name} (Test) ──")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
    print(f"   ROC-AUC: {auc:.4f}")


def run_training():
    X_train, X_test, y_train, y_test = load_data()

    rf  = train_random_forest(X_train, y_train)
    xgb = train_xgboost(X_train, y_train)

    evaluate_quick(rf,  "Random Forest", X_test, y_test)
    evaluate_quick(xgb, "XGBoost",       X_test, y_test)

    print("\n[✓] Both models trained and saved successfully!")
    return rf, xgb


if __name__ == "__main__":
    run_training()
