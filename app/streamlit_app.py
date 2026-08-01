"""
Customer Churn Prediction — Streamlit Dashboard
4-page interactive app: Overview | EDA | Model Performance | Live Prediction
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ─── Path setup ───────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from visualizations  import get_all_eda_charts
from model_evaluation import (
    get_metrics, plot_confusion_matrix, plot_roc_curves,
    plot_feature_importance, plot_metrics_comparison
)

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnSight — ML Dashboard",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Global CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark background */
.stApp {
    background: linear-gradient(135deg, #0f172a 0%, #1a1f35 100%);
    color: #e2e8f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    border-right: 1px solid #334155;
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

/* KPI Metric Cards */
.kpi-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 24px 20px;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
    margin: 4px 0;
}
.kpi-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 32px rgba(99,102,241,0.25);
}
.kpi-title  { font-size: 13px; color: #94a3b8; font-weight: 500; letter-spacing: 0.05em; text-transform: uppercase; margin-bottom: 8px; }
.kpi-value  { font-size: 36px; font-weight: 700; color: #e2e8f0; }
.kpi-sub    { font-size: 12px; color: #64748b; margin-top: 4px; }
.kpi-accent { color: #6366f1; }
.kpi-danger { color: #ef4444; }
.kpi-green  { color: #10b981; }
.kpi-amber  { color: #f59e0b; }

/* Section headers */
.section-header {
    font-size: 22px;
    font-weight: 700;
    color: #e2e8f0;
    margin: 28px 0 16px 0;
    padding-bottom: 10px;
    border-bottom: 2px solid #6366f1;
    display: flex;
    align-items: center;
    gap: 10px;
}

/* Prediction result cards */
.pred-churn {
    background: linear-gradient(135deg, #450a0a, #7f1d1d);
    border: 1px solid #ef4444;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
    animation: pulse 2s infinite;
}
.pred-safe {
    background: linear-gradient(135deg, #052e16, #14532d);
    border: 1px solid #10b981;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
}
@keyframes pulse {
    0%   { box-shadow: 0 0 0 0 rgba(239,68,68,0.4); }
    70%  { box-shadow: 0 0 0 10px rgba(239,68,68,0); }
    100% { box-shadow: 0 0 0 0 rgba(239,68,68,0); }
}
.pred-icon  { font-size: 52px; margin-bottom: 10px; }
.pred-label { font-size: 28px; font-weight: 700; }
.pred-prob  { font-size: 16px; color: #94a3b8; margin-top: 6px; }

/* Sidebar nav buttons */
div[data-testid="stSidebarNav"] { display: none; }

/* Streamlit metric tweaks */
[data-testid="stMetricValue"] { font-size: 2rem !important; color: #6366f1 !important; }
[data-testid="stMetricLabel"] { color: #94a3b8 !important; }

/* Tables */
.stDataFrame { border-radius: 12px; overflow: hidden; }

/* Horizontal rule */
hr { border-color: #334155; }

/* Selectbox / inputs */
.stSelectbox > div > div { background: #1e293b !important; color: #e2e8f0 !important; }
.stSlider > div > div > div { background: #6366f1 !important; }
.stNumberInput input { background: #1e293b !important; color: #e2e8f0 !important; }

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #4f46e5);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 10px 28px;
    font-size: 16px;
    transition: all 0.2s;
    width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #4f46e5, #4338ca);
    box-shadow: 0 4px 20px rgba(99,102,241,0.4);
    transform: translateY(-1px);
}

/* Toast-style info box */
.info-box {
    background: #1e293b;
    border-left: 4px solid #6366f1;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 10px 0;
    font-size: 14px;
    color: #94a3b8;
}
</style>
""", unsafe_allow_html=True)


# ─── Cache helpers ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_processed_data():
    X_train = pd.read_csv(os.path.join(ROOT, "data", "processed", "X_train.csv"))
    X_test  = pd.read_csv(os.path.join(ROOT, "data", "processed", "X_test.csv"))
    y_train = pd.read_csv(os.path.join(ROOT, "data", "processed", "y_train.csv")).squeeze()
    y_test  = pd.read_csv(os.path.join(ROOT, "data", "processed", "y_test.csv")).squeeze()
    raw     = pd.read_csv(os.path.join(ROOT, "data", "raw", "telco_churn.csv"))
    raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce")
    raw["TotalCharges"].fillna(raw["TotalCharges"].median(), inplace=True)
    raw["Churn"] = (raw["Churn"] == "Yes").astype(int)
    return X_train, X_test, y_train, y_test, raw


@st.cache_resource(show_spinner=False)
def load_models():
    rf  = joblib.load(os.path.join(ROOT, "models", "random_forest_model.pkl"))
    xgb = joblib.load(os.path.join(ROOT, "models", "xgboost_model.pkl"))
    scaler  = joblib.load(os.path.join(ROOT, "models", "scaler.pkl"))
    feature_names = joblib.load(os.path.join(ROOT, "models", "feature_names.pkl"))
    return rf, xgb, scaler, feature_names


# ─── Sidebar ──────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding: 20px 0 10px 0;">
            <div style="font-size:42px;">📉</div>
            <div style="font-size:20px; font-weight:700; color:#e2e8f0;">ChurnSight</div>
            <div style="font-size:12px; color:#64748b; margin-top:4px;">ML-Powered Churn Intelligence</div>
        </div>
        <hr style="border-color:#334155; margin: 10px 0 20px 0;">
        """, unsafe_allow_html=True)

        page = st.radio(
            "Navigation",
            ["🏠  Overview", "📊  Exploratory Analysis", "🤖  Model Performance", "🎯  Live Prediction"],
            label_visibility="collapsed",
        )

        st.markdown("<hr style='border-color:#334155; margin:24px 0 16px 0;'>", unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:11px; color:#475569; text-align:center; line-height:1.8;">
            <b style="color:#64748b;">Models</b><br>
            🌲 Random Forest<br>
            ⚡ XGBoost<br><br>
            <b style="color:#64748b;">Dataset</b><br>
            Synthetic Telco Churn<br>
            7,043 customers · 20 features<br><br>
            <b style="color:#64748b;">Intern Project</b><br>
            Customer Churn Prediction<br>
            Using Machine Learning
        </div>
        """, unsafe_allow_html=True)

    return page.strip().split("  ", 1)[-1]


# ─── Page 1: Overview ─────────────────────────────────────────────────────────
def page_overview(X_train, X_test, y_train, y_test, raw, rf, xgb, feature_names):
    st.markdown('<div class="section-header">🏠 Project Overview</div>', unsafe_allow_html=True)

    total = len(raw)
    churned = raw["Churn"].sum()
    churn_rate = churned / total * 100
    avg_tenure = raw["tenure"].mean()
    avg_charges = raw["MonthlyCharges"].mean()

    # KPI Row 1
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Total Customers</div>
            <div class="kpi-value kpi-accent">{total:,}</div>
            <div class="kpi-sub">in dataset</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Churned Customers</div>
            <div class="kpi-value kpi-danger">{churned:,}</div>
            <div class="kpi-sub">left the service</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Churn Rate</div>
            <div class="kpi-value kpi-amber">{churn_rate:.1f}%</div>
            <div class="kpi-sub">overall</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Avg Monthly Charges</div>
            <div class="kpi-value kpi-green">${avg_charges:.2f}</div>
            <div class="kpi-sub">per customer</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Model KPI Row
    m_rf  = get_metrics(rf,  X_test, y_test, "Random Forest")
    m_xgb = get_metrics(xgb, X_test, y_test, "XGBoost")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">🌲 RF Accuracy</div>
            <div class="kpi-value kpi-accent">{m_rf['accuracy']*100:.1f}%</div>
            <div class="kpi-sub">Random Forest</div>
        </div>""", unsafe_allow_html=True)
    with c6:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">🌲 RF ROC-AUC</div>
            <div class="kpi-value kpi-accent">{m_rf['roc_auc']:.3f}</div>
            <div class="kpi-sub">Random Forest</div>
        </div>""", unsafe_allow_html=True)
    with c7:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">⚡ XGB Accuracy</div>
            <div class="kpi-value kpi-amber">{m_xgb['accuracy']*100:.1f}%</div>
            <div class="kpi-sub">XGBoost</div>
        </div>""", unsafe_allow_html=True)
    with c8:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">⚡ XGB ROC-AUC</div>
            <div class="kpi-value kpi-amber">{m_xgb['roc_auc']:.3f}</div>
            <div class="kpi-sub">XGBoost</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts row
    col_a, col_b = st.columns([1, 2])
    with col_a:
        # Churn donut
        from visualizations import churn_distribution
        st.plotly_chart(churn_distribution(raw), use_container_width=True)
    with col_b:
        # Feature importance (XGB) preview
        fig_fi = plot_feature_importance(xgb, feature_names, "Top Feature Importances (XGBoost)", top_n=12)
        st.plotly_chart(fig_fi, use_container_width=True)

    # Dataset preview
    st.markdown('<div class="section-header">📋 Dataset Preview</div>', unsafe_allow_html=True)
    st.markdown('<div class="info-box">Showing first 10 rows of the raw dataset. Total: 7,043 rows × 21 columns.</div>', unsafe_allow_html=True)

    preview = pd.read_csv(os.path.join(ROOT, "data", "raw", "telco_churn.csv")).head(10)
    st.dataframe(preview, use_container_width=True, height=280)

    # Project info
    st.markdown('<div class="section-header">📁 Project Architecture</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="kpi-card" style="text-align:left;">
            <div class="kpi-title">🔧 Pipeline Steps</div>
            <div style="font-size:13px; color:#94a3b8; line-height:2;">
                ① Generate synthetic dataset<br>
                ② Clean & impute missing values<br>
                ③ Encode categorical features<br>
                ④ Scale numeric features<br>
                ⑤ 80/20 train-test split
            </div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="kpi-card" style="text-align:left;">
            <div class="kpi-title">🤖 ML Models</div>
            <div style="font-size:13px; color:#94a3b8; line-height:2;">
                🌲 Random Forest (GridSearchCV)<br>
                ⚡ XGBoost (scale_pos_weight)<br>
                📊 5-Fold Stratified CV<br>
                🎯 Optimized for ROC-AUC<br>
                💾 Saved as .pkl via joblib
            </div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="kpi-card" style="text-align:left;">
            <div class="kpi-title">📊 Tech Stack</div>
            <div style="font-size:13px; color:#94a3b8; line-height:2;">
                🐍 Python 3.10+<br>
                🐼 Pandas · NumPy<br>
                📈 Plotly · Seaborn<br>
                🧠 Scikit-learn · XGBoost<br>
                🖥️ Streamlit · Power BI
            </div>
        </div>""", unsafe_allow_html=True)


# ─── Page 2: EDA ──────────────────────────────────────────────────────────────
def page_eda(raw):
    st.markdown('<div class="section-header">📊 Exploratory Data Analysis</div>', unsafe_allow_html=True)

    # Process raw for EDA
    df = raw.copy()
    # OHE for chart functions
    cat_cols = ["MultipleLines","InternetService","OnlineSecurity","OnlineBackup",
                "DeviceProtection","TechSupport","StreamingTV","StreamingMovies",
                "Contract","PaymentMethod"]
    df_raw_orig = pd.read_csv(os.path.join(ROOT, "data", "raw", "telco_churn.csv"))
    df_raw_orig["TotalCharges"] = pd.to_numeric(df_raw_orig["TotalCharges"], errors="coerce")
    df_raw_orig["TotalCharges"].fillna(df_raw_orig["TotalCharges"].median(), inplace=True)
    df_raw_orig["Churn"] = (df_raw_orig["Churn"] == "Yes").astype(int)
    df_encoded = pd.get_dummies(df_raw_orig, columns=cat_cols)
    bool_cols = df_encoded.select_dtypes("bool").columns
    df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)

    charts = get_all_eda_charts(df_encoded)

    # Row 1
    c1, c2 = st.columns(2)
    with c1: st.plotly_chart(charts["churn_dist"],  use_container_width=True)
    with c2: st.plotly_chart(charts["by_contract"], use_container_width=True)

    # Row 2
    c3, c4 = st.columns(2)
    with c3: st.plotly_chart(charts["tenure"],         use_container_width=True)
    with c4: st.plotly_chart(charts["monthly_charge"], use_container_width=True)

    # Row 3
    c5, c6 = st.columns(2)
    with c5: st.plotly_chart(charts["senior"],  use_container_width=True)
    with c6: st.plotly_chart(charts["payment"], use_container_width=True)

    # Full width
    st.plotly_chart(charts["internet"],     use_container_width=True)
    st.plotly_chart(charts["correlation"],  use_container_width=True)

    # Summary stats
    st.markdown('<div class="section-header">📐 Statistical Summary</div>', unsafe_allow_html=True)
    num_df = df_raw_orig[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]].describe().round(2)
    st.dataframe(num_df, use_container_width=True)


# ─── Page 3: Model Performance ────────────────────────────────────────────────
def page_model_performance(X_test, y_test, rf, xgb, feature_names):
    st.markdown('<div class="section-header">🤖 Model Performance</div>', unsafe_allow_html=True)

    m_rf  = get_metrics(rf,  X_test, y_test, "Random Forest")
    m_xgb = get_metrics(xgb, X_test, y_test, "XGBoost")

    # Metrics comparison table
    st.markdown('<div class="section-header">📊 Metrics Comparison</div>', unsafe_allow_html=True)
    metrics_df = pd.DataFrame([
        {
            "Model": "🌲 Random Forest",
            "Accuracy":  f"{m_rf['accuracy']*100:.2f}%",
            "Precision": f"{m_rf['precision']*100:.2f}%",
            "Recall":    f"{m_rf['recall']*100:.2f}%",
            "F1-Score":  f"{m_rf['f1']*100:.2f}%",
            "ROC-AUC":   f"{m_rf['roc_auc']:.4f}",
        },
        {
            "Model": "⚡ XGBoost",
            "Accuracy":  f"{m_xgb['accuracy']*100:.2f}%",
            "Precision": f"{m_xgb['precision']*100:.2f}%",
            "Recall":    f"{m_xgb['recall']*100:.2f}%",
            "F1-Score":  f"{m_xgb['f1']*100:.2f}%",
            "ROC-AUC":   f"{m_xgb['roc_auc']:.4f}",
        }
    ])
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    # Metrics comparison bar
    st.plotly_chart(plot_metrics_comparison(m_rf, m_xgb), use_container_width=True)

    # ROC Curves
    st.markdown('<div class="section-header">📈 ROC Curves</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_roc_curves(y_test, m_rf["y_proba"], m_xgb["y_proba"]), use_container_width=True)

    # Confusion Matrices
    st.markdown('<div class="section-header">🔲 Confusion Matrices</div>', unsafe_allow_html=True)
    cm1, cm2 = st.columns(2)
    with cm1:
        st.plotly_chart(plot_confusion_matrix(y_test, m_rf["y_pred"],  "Confusion Matrix — Random Forest"), use_container_width=True)
    with cm2:
        st.plotly_chart(plot_confusion_matrix(y_test, m_xgb["y_pred"], "Confusion Matrix — XGBoost"),       use_container_width=True)

    # Feature Importance
    st.markdown('<div class="section-header">🏆 Feature Importance</div>', unsafe_allow_html=True)
    fi1, fi2 = st.columns(2)
    with fi1:
        st.plotly_chart(plot_feature_importance(rf,  feature_names, "Random Forest — Top 15", 15), use_container_width=True)
    with fi2:
        st.plotly_chart(plot_feature_importance(xgb, feature_names, "XGBoost — Top 15",       15), use_container_width=True)


# ─── Page 4: Live Prediction ──────────────────────────────────────────────────
def page_predict(rf, xgb, scaler, feature_names):
    st.markdown('<div class="section-header">🎯 Live Churn Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="info-box">Fill in the customer details below and click <b>Predict Churn</b> to get an instant prediction from both models.</div>', unsafe_allow_html=True)

    with st.form("prediction_form"):
        st.markdown("### 👤 Customer Demographics")
        d1, d2, d3, d4 = st.columns(4)
        with d1: gender         = st.selectbox("Gender",         ["Male", "Female"])
        with d2: senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
        with d3: partner        = st.selectbox("Partner",        ["No", "Yes"])
        with d4: dependents     = st.selectbox("Dependents",     ["No", "Yes"])

        st.markdown("### 📋 Account Information")
        a1, a2, a3 = st.columns(3)
        with a1: tenure           = st.slider("Tenure (months)", 1, 72, 12)
        with a2: monthly_charges  = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, 0.5)
        with a3: contract         = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

        a4, a5 = st.columns(2)
        with a4: payment_method   = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        with a5: paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])

        st.markdown("### 🌐 Services")
        s1, s2, s3 = st.columns(3)
        with s1:
            phone_service    = st.selectbox("Phone Service",     ["Yes", "No"])
            multiple_lines   = st.selectbox("Multiple Lines",    ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service",  ["Fiber optic", "DSL", "No"])
        with s2:
            online_security   = st.selectbox("Online Security",   ["No", "Yes", "No internet service"])
            online_backup     = st.selectbox("Online Backup",     ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        with s3:
            tech_support     = st.selectbox("Tech Support",      ["No", "Yes", "No internet service"])
            streaming_tv     = st.selectbox("Streaming TV",      ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies",  ["No", "Yes", "No internet service"])

        submitted = st.form_submit_button("🔮 Predict Churn", use_container_width=True)

    if submitted:
        # Build raw-style dict
        raw_input = {
            "gender":           1 if gender == "Male" else 0,
            "SeniorCitizen":    1 if senior_citizen == "Yes" else 0,
            "Partner":          1 if partner == "Yes" else 0,
            "Dependents":       1 if dependents == "Yes" else 0,
            "tenure":           tenure,
            "PhoneService":     1 if phone_service == "Yes" else 0,
            "PaperlessBilling": 1 if paperless_billing == "Yes" else 0,
            "MonthlyCharges":   monthly_charges,
            "TotalCharges":     tenure * monthly_charges,
            "charges_per_tenure": monthly_charges / (tenure + 1),
        }

        # Multi-category OHE
        cat_options = {
            "MultipleLines":   ["No", "No phone service", "Yes"],
            "InternetService": ["DSL", "Fiber optic", "No"],
            "OnlineSecurity":  ["No", "No internet service", "Yes"],
            "OnlineBackup":    ["No", "No internet service", "Yes"],
            "DeviceProtection":["No", "No internet service", "Yes"],
            "TechSupport":     ["No", "No internet service", "Yes"],
            "StreamingTV":     ["No", "No internet service", "Yes"],
            "StreamingMovies": ["No", "No internet service", "Yes"],
            "Contract":        ["Month-to-month", "One year", "Two year"],
            "PaymentMethod":   ["Bank transfer (automatic)", "Credit card (automatic)",
                                "Electronic check", "Mailed check"],
        }
        selected = {
            "MultipleLines":    multiple_lines,
            "InternetService":  internet_service,
            "OnlineSecurity":   online_security,
            "OnlineBackup":     online_backup,
            "DeviceProtection": device_protection,
            "TechSupport":      tech_support,
            "StreamingTV":      streaming_tv,
            "StreamingMovies":  streaming_movies,
            "Contract":         contract,
            "PaymentMethod":    payment_method,
        }
        for col, options in cat_options.items():
            for opt in options:
                col_name = f"{col}_{opt}"
                raw_input[col_name] = 1 if selected[col] == opt else 0

        # Build dataframe aligned to feature_names
        input_df = pd.DataFrame([{f: raw_input.get(f, 0) for f in feature_names}])

        # Scale numerics
        num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "charges_per_tenure"]
        num_cols_present = [c for c in num_cols if c in input_df.columns]
        input_df[num_cols_present] = scaler.transform(input_df[num_cols_present])

        # Predict
        rf_pred   = rf.predict(input_df)[0]
        rf_prob   = rf.predict_proba(input_df)[0][1]
        xgb_pred  = xgb.predict(input_df)[0]
        xgb_prob  = xgb.predict_proba(input_df)[0][1]

        # Ensemble (average probability)
        ensemble_prob = (rf_prob + xgb_prob) / 2
        ensemble_pred = 1 if ensemble_prob >= 0.5 else 0

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">📊 Prediction Results</div>', unsafe_allow_html=True)

        r1, r2, r3 = st.columns(3)
        for col, name, pred, prob, icon in [
            (r1, "🌲 Random Forest", rf_pred,       rf_prob,       "🌲"),
            (r2, "⚡ XGBoost",       xgb_pred,      xgb_prob,      "⚡"),
            (r3, "🔮 Ensemble",      ensemble_pred, ensemble_prob, "🔮"),
        ]:
            is_churn = pred == 1
            card_cls = "pred-churn" if is_churn else "pred-safe"
            label    = "⚠️ CHURN RISK" if is_churn else "✅ RETAINED"
            prob_pct = f"{prob*100:.1f}% churn probability"
            with col:
                st.markdown(f"""
                <div class="{card_cls}">
                    <div class="pred-icon">{icon}</div>
                    <div style="font-size:13px; color:#94a3b8; margin-bottom:6px;">{name}</div>
                    <div class="pred-label">{label}</div>
                    <div class="pred-prob">{prob_pct}</div>
                </div>""", unsafe_allow_html=True)

        # Risk gauge
        st.markdown("<br>", unsafe_allow_html=True)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=ensemble_prob * 100,
            title={"text": "Ensemble Churn Risk Score", "font": {"color": "#e2e8f0", "size": 18}},
            number={"suffix": "%", "font": {"color": "#e2e8f0", "size": 36}},
            delta={"reference": 50, "increasing": {"color": "#ef4444"}, "decreasing": {"color": "#10b981"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748b"},
                "bar":  {"color": "#ef4444" if ensemble_prob > 0.5 else "#10b981"},
                "bgcolor": "#1e293b",
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0,  30],  "color": "#052e16"},
                    {"range": [30, 60],  "color": "#422006"},
                    {"range": [60, 100], "color": "#450a0a"},
                ],
                "threshold": {
                    "line": {"color": "#f59e0b", "width": 3},
                    "thickness": 0.8,
                    "value": 50,
                },
            },
        ))
        fig_gauge.update_layout(
            paper_bgcolor="#0f172a",
            font_color="#e2e8f0",
            height=320,
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Recommendations
        st.markdown('<div class="section-header">💡 Retention Recommendations</div>', unsafe_allow_html=True)
        recs = []
        if contract == "Month-to-month":
            recs.append("📋 Offer a **discounted annual contract** to increase commitment")
        if payment_method == "Electronic check":
            recs.append("💳 Encourage switch to **automatic payment** for convenience")
        if online_security == "No":
            recs.append("🔒 Upsell **Online Security** add-on to increase stickiness")
        if tech_support == "No":
            recs.append("🛠️ Offer **Tech Support** package to reduce friction")
        if tenure < 12:
            recs.append("🎁 Provide a **loyalty discount** for staying beyond 12 months")
        if not recs:
            recs.append("✅ Customer profile looks stable — maintain current service quality")

        for rec in recs:
            st.markdown(f"- {rec}")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    page = render_sidebar()

    # Check if models exist
    models_dir  = os.path.join(ROOT, "models")
    models_ready = (
        os.path.exists(os.path.join(models_dir, "random_forest_model.pkl")) and
        os.path.exists(os.path.join(models_dir, "xgboost_model.pkl"))
    )

    if not models_ready:
        st.error("⚠️ Models not found! Please run `python run.py` first to train the models.")
        st.code("python run.py", language="bash")
        return

    with st.spinner("Loading data and models …"):
        X_train, X_test, y_train, y_test, raw = load_processed_data()
        rf, xgb, scaler, feature_names         = load_models()

    if   page == "Overview":             page_overview(X_train, X_test, y_train, y_test, raw, rf, xgb, feature_names)
    elif page == "Exploratory Analysis": page_eda(raw)
    elif page == "Model Performance":    page_model_performance(X_test, y_test, rf, xgb, feature_names)
    elif page == "Live Prediction":      page_predict(rf, xgb, scaler, feature_names)


if __name__ == "__main__":
    main()
