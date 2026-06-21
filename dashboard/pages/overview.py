import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from utils.data_loader import get_reasoning_data

# --------------------------------------------------
# Configuration
# --------------------------------------------------

SAVE_FIGURES = True

FIGURE_DIR = Path(
    "results/dashboard_figures"
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# --------------------------------------------------
# Dataset & Model Selection
# --------------------------------------------------

dataset_name = st.session_state.get(
    "selected_dataset",
    "All"
)

model_key = st.session_state.get(
    "selected_model",
    "lstm"
)

model_name = st.session_state.get(
    "selected_model_name",
    "LSTM"
)

df = get_reasoning_data(dataset_name, model_key)

# --------------------------------------------------
# Page Title
# --------------------------------------------------

st.title("📊 Framework Overview")

st.markdown(
    f"Currently viewing: **{dataset_name}** | Model: **{model_name}**"
)

# --------------------------------------------------
# Empty Check
# --------------------------------------------------

if df.empty:
    st.error("No data available.")
    st.stop()

# --------------------------------------------------
# KPI Calculations
# --------------------------------------------------

total_engines = len(df)

avg_rul = df["Predicted_RUL"].mean()

avg_uncertainty = df["Uncertainty"].mean()

avg_risk = df["Risk_Score"].mean()

critical_count = (
    df["Reasoning_Priority"]
    .eq("CRITICAL")
    .sum()
)

# --------------------------------------------------
# KPI Cards
# --------------------------------------------------

st.subheader("Framework Summary")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Engines",
    f"{total_engines}"
)

col2.metric(
    "Avg RUL",
    f"{avg_rul:.1f}"
)

col3.metric(
    "Avg Uncertainty",
    f"{avg_uncertainty:.2f}"
)

col4.metric(
    "Avg Risk",
    f"{avg_risk:.2f}"
)

col5.metric(
    "Critical Cases",
    critical_count
)

st.divider()

# --------------------------------------------------
# Distribution Data
# --------------------------------------------------

risk_counts = (
    df["Risk_Category"]
    .value_counts()
)

priority_counts = (
    df["Reasoning_Priority"]
    .value_counts()
)

confidence_counts = (
    df["Decision_Confidence"]
    .value_counts()
)

# --------------------------------------------------
# Three Chart Layout
# --------------------------------------------------

st.subheader(
    "Framework Distributions"
)

col1, col2, col3 = st.columns(3)

# --------------------------------------------------
# Risk Distribution
# --------------------------------------------------

with col1:

    fig1, ax1 = plt.subplots()

    ax1.pie(
        risk_counts.values,
        labels=risk_counts.index,
        autopct="%1.1f%%",
        wedgeprops={"width": 0.4}
    )

    ax1.set_title(
        "Risk Distribution"
    )

    st.pyplot(fig1)

    if SAVE_FIGURES:
        fig1.savefig(
            FIGURE_DIR /
            "risk_distribution.png",
            bbox_inches="tight"
        )

# --------------------------------------------------
# Priority Distribution
# --------------------------------------------------

with col2:

    fig2, ax2 = plt.subplots()

    ax2.pie(
        priority_counts.values,
        labels=priority_counts.index,
        autopct="%1.1f%%",
        wedgeprops={"width": 0.4}
    )

    ax2.set_title(
        "Priority Distribution"
    )

    st.pyplot(fig2)

    if SAVE_FIGURES:
        fig2.savefig(
            FIGURE_DIR /
            "priority_distribution.png",
            bbox_inches="tight"
        )

# --------------------------------------------------
# Confidence Distribution
# --------------------------------------------------

with col3:

    fig3, ax3 = plt.subplots()

    ax3.pie(
        confidence_counts.values,
        labels=confidence_counts.index,
        autopct="%1.1f%%",
        wedgeprops={"width": 0.4}
    )

    ax3.set_title(
        "Confidence Distribution"
    )

    st.pyplot(fig3)

    if SAVE_FIGURES:
        fig3.savefig(
            FIGURE_DIR /
            "confidence_distribution.png",
            bbox_inches="tight"
        )

# --------------------------------------------------
# High Priority Cases
# --------------------------------------------------

st.divider()

st.subheader(
    "High Priority Maintenance Cases"
)

high_priority_df = df[
    df["Reasoning_Priority"]
    .isin(["CRITICAL", "HIGH"])
]

columns_to_show = [
    "Predicted_RUL",
    "Risk_Category",
    "Decision_Confidence",
    "Reasoning_Priority",
    "Recommendation"
]

st.dataframe(
    high_priority_df[
        columns_to_show
    ].head(20),
    width="stretch"
)

# --------------------------------------------------
# Framework Description
# --------------------------------------------------

st.divider()

st.subheader(
    "Framework Contribution"
)

st.info(
    """
    This framework integrates:

    • LSTM-based Remaining Useful Life prediction

    • SHAP explainability

    • MC Dropout uncertainty estimation

    • Composite risk assessment

    • Rule-based reasoning

    • Maintenance recommendation

    into a unified maintenance decision-support system.
    """
)