"""
Model Evaluation
Generates comprehensive metrics, confusion matrix, ROC curves, and feature importance.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report
)

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR   = os.path.join(ROOT, "data", "processed")
MODELS_DIR = os.path.join(ROOT, "models")
REPORT_DIR = os.path.join(ROOT, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)


def load_artifacts():
    rf  = joblib.load(os.path.join(MODELS_DIR, "random_forest_model.pkl"))
    xgb = joblib.load(os.path.join(MODELS_DIR, "xgboost_model.pkl"))
    X_test  = pd.read_csv(os.path.join(PROC_DIR, "X_test.csv"))
    y_test  = pd.read_csv(os.path.join(PROC_DIR, "y_test.csv")).squeeze()
    feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))
    return rf, xgb, X_test, y_test, feature_names


def get_metrics(model, X, y, name: str) -> dict:
    y_pred  = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    return {
        "model"    : name,
        "accuracy" : round(accuracy_score(y, y_pred),  4),
        "precision": round(precision_score(y, y_pred), 4),
        "recall"   : round(recall_score(y, y_pred),    4),
        "f1"       : round(f1_score(y, y_pred),        4),
        "roc_auc"  : round(roc_auc_score(y, y_proba),  4),
        "y_pred"   : y_pred,
        "y_proba"  : y_proba,
    }


# ─── Confusion Matrix (Plotly) ─────────────────────────────────────────────
def plot_confusion_matrix(y_test, y_pred, title: str) -> go.Figure:
    cm     = confusion_matrix(y_test, y_pred)
    labels = ["No Churn", "Churn"]
    fig = px.imshow(
        cm, text_auto=True,
        x=labels, y=labels,
        color_continuous_scale="Blues",
        title=title,
        labels={"x": "Predicted", "y": "Actual"},
    )
    fig.update_layout(
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        font_color="#e2e8f0",
        title_font_size=16,
    )
    return fig


# ─── ROC Curves (Plotly) ───────────────────────────────────────────────────
def plot_roc_curves(y_test, rf_proba, xgb_proba) -> go.Figure:
    fpr_rf,  tpr_rf,  _ = roc_curve(y_test, rf_proba)
    fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb_proba)
    auc_rf  = auc(fpr_rf,  tpr_rf)
    auc_xgb = auc(fpr_xgb, tpr_xgb)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr_rf, y=tpr_rf, name=f"Random Forest (AUC={auc_rf:.3f})",
        mode="lines", line=dict(color="#6366f1", width=2.5)
    ))
    fig.add_trace(go.Scatter(
        x=fpr_xgb, y=tpr_xgb, name=f"XGBoost (AUC={auc_xgb:.3f})",
        mode="lines", line=dict(color="#f59e0b", width=2.5)
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], name="Random Baseline",
        mode="lines", line=dict(color="#64748b", dash="dash")
    ))
    fig.update_layout(
        title="ROC Curve Comparison",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
        font_color="#e2e8f0",
        legend=dict(bgcolor="#1e293b", bordercolor="#334155"),
    )
    return fig


# ─── Feature Importance (Plotly) ──────────────────────────────────────────
def plot_feature_importance(model, feature_names: list, title: str, top_n: int = 20) -> go.Figure:
    importances = model.feature_importances_
    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df = df.nlargest(top_n, "importance").sort_values("importance")

    fig = px.bar(
        df, x="importance", y="feature", orientation="h",
        title=title,
        color="importance",
        color_continuous_scale="Viridis",
    )
    fig.update_layout(
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
        font_color="#e2e8f0",
        showlegend=False,
        height=600,
        yaxis=dict(tickfont=dict(size=11)),
    )
    return fig


# ─── Metrics Comparison Bar Chart ─────────────────────────────────────────
def plot_metrics_comparison(metrics_rf: dict, metrics_xgb: dict) -> go.Figure:
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels       = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    rf_vals  = [metrics_rf[m]  for m in metric_names]
    xgb_vals = [metrics_xgb[m] for m in metric_names]

    fig = go.Figure(data=[
        go.Bar(name="Random Forest", x=labels, y=rf_vals,  marker_color="#6366f1"),
        go.Bar(name="XGBoost",       x=labels, y=xgb_vals, marker_color="#f59e0b"),
    ])
    fig.update_layout(
        barmode="group",
        title="Model Performance Comparison",
        yaxis=dict(title="Score", range=[0.5, 1.0]),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
        font_color="#e2e8f0",
        legend=dict(bgcolor="#1e293b"),
    )
    return fig


def generate_all_evaluation_figures():
    rf, xgb, X_test, y_test, feature_names = load_artifacts()
    m_rf  = get_metrics(rf,  X_test, y_test, "Random Forest")
    m_xgb = get_metrics(xgb, X_test, y_test, "XGBoost")

    # Print summary
    print("\n══════════════ Evaluation Summary ══════════════")
    for m in [m_rf, m_xgb]:
        print(f"  {m['model']:>15} │ Acc:{m['accuracy']:.3f} │ "
              f"P:{m['precision']:.3f} │ R:{m['recall']:.3f} │ "
              f"F1:{m['f1']:.3f} │ AUC:{m['roc_auc']:.3f}")

    figs = {
        "cm_rf"        : plot_confusion_matrix(y_test, m_rf["y_pred"],  "Confusion Matrix — Random Forest"),
        "cm_xgb"       : plot_confusion_matrix(y_test, m_xgb["y_pred"], "Confusion Matrix — XGBoost"),
        "roc"          : plot_roc_curves(y_test, m_rf["y_proba"], m_xgb["y_proba"]),
        "fi_rf"        : plot_feature_importance(rf,  feature_names, "Feature Importance — Random Forest"),
        "fi_xgb"       : plot_feature_importance(xgb, feature_names, "Feature Importance — XGBoost"),
        "metrics_comp" : plot_metrics_comparison(m_rf, m_xgb),
    }
    return figs, m_rf, m_xgb


if __name__ == "__main__":
    generate_all_evaluation_figures()
    print("[✓] Evaluation figures generated.")
