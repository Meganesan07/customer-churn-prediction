"""
EDA Visualizations
Interactive Plotly + Seaborn charts for exploratory data analysis.
"""

import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─── Dark theme palette ───────────────────────────────────────────────────
BG_DARK  = "#0f172a"
BG_CARD  = "#1e293b"
FG       = "#e2e8f0"
ACCENT1  = "#6366f1"   # indigo
ACCENT2  = "#f59e0b"   # amber
ACCENT3  = "#10b981"   # emerald
ACCENT4  = "#ef4444"   # red
COLOR_SEQ = [ACCENT1, ACCENT2, ACCENT3, ACCENT4, "#8b5cf6", "#06b6d4"]

LAYOUT_BASE = dict(
    paper_bgcolor=BG_DARK,
    plot_bgcolor=BG_CARD,
    font=dict(color=FG, family="Inter, sans-serif"),
    margin=dict(l=40, r=40, t=60, b=40),
)


def _apply(fig: go.Figure) -> go.Figure:
    fig.update_layout(**LAYOUT_BASE)
    fig.update_xaxes(gridcolor="#334155", zerolinecolor="#334155")
    fig.update_yaxes(gridcolor="#334155", zerolinecolor="#334155")
    return fig


# ── 1. Churn Distribution ──────────────────────────────────────────────────
def churn_distribution(df: pd.DataFrame) -> go.Figure:
    counts = df["Churn"].value_counts().rename({1: "Churn", 0: "No Churn"})
    fig = go.Figure(go.Pie(
        labels=counts.index,
        values=counts.values,
        hole=0.55,
        marker=dict(colors=[ACCENT4, ACCENT3]),
        textfont_size=14,
    ))
    fig.update_layout(
        title="Overall Churn Distribution",
        annotations=[dict(text=f"{(df['Churn']==1).mean():.1%}<br>Churn", x=0.5, y=0.5,
                          font_size=18, font_color=ACCENT4, showarrow=False)],
        **LAYOUT_BASE,
    )
    return fig


# ── 2. Churn by Contract Type ──────────────────────────────────────────────
def churn_by_contract(df: pd.DataFrame) -> go.Figure:
    # Reconstruct contract from OHE columns
    contract_cols = [c for c in df.columns if c.startswith("Contract_")]
    if contract_cols and "Contract" not in df.columns:
        # Decode from OHE
        df = df.copy()
        df["Contract"] = "Unknown"
        for col in contract_cols:
            label = col.replace("Contract_", "")
            df.loc[df[col] == 1, "Contract"] = label

    if "Contract" not in df.columns:
        return go.Figure()

    grp = df.groupby("Contract")["Churn"].mean().reset_index()
    grp.columns = ["Contract", "ChurnRate"]
    grp["ChurnRate"] = grp["ChurnRate"] * 100

    fig = px.bar(grp, x="Contract", y="ChurnRate",
                 color="ChurnRate", color_continuous_scale="Reds",
                 title="Churn Rate by Contract Type",
                 labels={"ChurnRate": "Churn Rate (%)"})
    return _apply(fig)


# ── 3. Tenure vs Churn ─────────────────────────────────────────────────────
def tenure_vs_churn(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for label, color, name in [(0, ACCENT3, "No Churn"), (1, ACCENT4, "Churn")]:
        sub = df[df["Churn"] == label]["tenure"]
        fig.add_trace(go.Histogram(
            x=sub, name=name, opacity=0.75,
            marker_color=color, nbinsx=36,
        ))
    fig.update_layout(
        barmode="overlay",
        title="Tenure Distribution by Churn",
        xaxis_title="Tenure (months)",
        yaxis_title="Count",
        **LAYOUT_BASE,
    )
    fig.update_xaxes(gridcolor="#334155")
    fig.update_yaxes(gridcolor="#334155")
    return fig


# ── 4. Monthly Charges Distribution ────────────────────────────────────────
def monthly_charges_dist(df: pd.DataFrame) -> go.Figure:
    # rgba fill colors (Plotly Violin does not accept 8-digit hex alpha)
    fill_map = {
        ACCENT1: "rgba(99,102,241,0.33)",   # indigo with opacity
        ACCENT2: "rgba(245,158,11,0.33)",   # amber with opacity
    }
    fig = go.Figure()
    for label, color, name in [(0, ACCENT1, "No Churn"), (1, ACCENT2, "Churn")]:
        sub = df[df["Churn"] == label]["MonthlyCharges"]
        fig.add_trace(go.Violin(
            x=[name] * len(sub), y=sub,
            name=name, box_visible=True,
            line_color=color, fillcolor=fill_map[color],
            meanline_visible=True,
        ))
    fig.update_layout(
        title="Monthly Charges Distribution by Churn",
        yaxis_title="Monthly Charges ($)",
        **LAYOUT_BASE,
    )
    return fig


# ── 5. Correlation Heatmap ─────────────────────────────────────────────────
def correlation_heatmap(df: pd.DataFrame, top_n: int = 20) -> go.Figure:
    num_df = df.select_dtypes(include=[np.number])
    # Select top_n features most correlated with Churn
    corr_with_churn = num_df.corr()["Churn"].abs().drop("Churn").nlargest(top_n - 1)
    cols = list(corr_with_churn.index) + ["Churn"]
    corr = num_df[cols].corr()

    fig = px.imshow(
        corr, text_auto=".2f",
        color_continuous_scale="RdBu_r",
        title=f"Correlation Heatmap (Top {top_n} Features)",
        zmin=-1, zmax=1,
    )
    fig.update_layout(**LAYOUT_BASE, height=650)
    return fig


# ── 6. Senior Citizen vs Churn ─────────────────────────────────────────────
def senior_vs_churn(df: pd.DataFrame) -> go.Figure:
    grp = df.groupby("SeniorCitizen")["Churn"].mean().reset_index()
    grp["SeniorCitizen"] = grp["SeniorCitizen"].map({0: "Non-Senior", 1: "Senior"})
    grp["ChurnRate"] = (grp["Churn"] * 100).round(1)

    fig = px.bar(
        grp, x="SeniorCitizen", y="ChurnRate",
        color="SeniorCitizen",
        color_discrete_sequence=[ACCENT3, ACCENT4],
        title="Churn Rate: Senior vs Non-Senior Citizens",
        labels={"ChurnRate": "Churn Rate (%)", "SeniorCitizen": ""},
        text="ChurnRate",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    return _apply(fig)


# ── 7. Payment Method vs Churn ─────────────────────────────────────────────
def payment_vs_churn(df: pd.DataFrame) -> go.Figure:
    pm_cols = [c for c in df.columns if c.startswith("PaymentMethod_")]
    if not pm_cols:
        return go.Figure()

    records = []
    for col in pm_cols:
        label = col.replace("PaymentMethod_", "").replace("_", " ")
        mask  = df[col] == 1
        if mask.sum() > 0:
            rate = df.loc[mask, "Churn"].mean() * 100
            records.append({"PaymentMethod": label, "ChurnRate": round(rate, 1)})

    grp = pd.DataFrame(records).sort_values("ChurnRate", ascending=True)

    fig = px.bar(
        grp, x="ChurnRate", y="PaymentMethod", orientation="h",
        color="ChurnRate", color_continuous_scale="Oranges",
        title="Churn Rate by Payment Method",
        labels={"ChurnRate": "Churn Rate (%)", "PaymentMethod": ""},
        text="ChurnRate",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    return _apply(fig)


# ── 8. Internet Service vs Churn ───────────────────────────────────────────
def internet_vs_churn(df: pd.DataFrame) -> go.Figure:
    is_cols = [c for c in df.columns if c.startswith("InternetService_")]
    if not is_cols:
        return go.Figure()

    records = []
    for col in is_cols:
        label = col.replace("InternetService_", "")
        mask  = df[col] == 1
        if mask.sum() > 0:
            rate = df.loc[mask, "Churn"].mean() * 100
            records.append({"InternetService": label, "ChurnRate": round(rate, 1),
                            "Count": int(mask.sum())})

    grp = pd.DataFrame(records)
    fig = px.bar(
        grp, x="InternetService", y="ChurnRate",
        color="InternetService",
        color_discrete_sequence=COLOR_SEQ,
        title="Churn Rate by Internet Service Type",
        labels={"ChurnRate": "Churn Rate (%)", "InternetService": ""},
        text="ChurnRate",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    return _apply(fig)


def get_all_eda_charts(df: pd.DataFrame) -> dict:
    """Return all EDA figures keyed by chart name."""
    return {
        "churn_dist"    : churn_distribution(df),
        "by_contract"   : churn_by_contract(df),
        "tenure"        : tenure_vs_churn(df),
        "monthly_charge": monthly_charges_dist(df),
        "correlation"   : correlation_heatmap(df),
        "senior"        : senior_vs_churn(df),
        "payment"       : payment_vs_churn(df),
        "internet"      : internet_vs_churn(df),
    }
