import streamlit as st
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

st.title("🧠 Reasoning Layer")

st.markdown(
    f"Currently viewing: **{dataset_name}** | Model: **{model_name}**"
)

if df.empty:
    st.error("No data available.")
    st.stop()

# --------------------------------------------------
# KPI Metrics
# --------------------------------------------------

critical_count = (
    df["Reasoning_Priority"]
    .eq("CRITICAL")
    .sum()
)

high_count = (
    df["Reasoning_Priority"]
    .eq("HIGH")
    .sum()
)

medium_count = (
    df["Reasoning_Priority"]
    .eq("MEDIUM")
    .sum()
)

low_count = (
    df["Reasoning_Priority"]
    .eq("LOW")
    .sum()
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Critical",
    critical_count
)

col2.metric(
    "High",
    high_count
)

col3.metric(
    "Medium",
    medium_count
)

col4.metric(
    "Low",
    low_count
)

st.divider()

# --------------------------------------------------
# Priority Distribution
# --------------------------------------------------

st.subheader(
    "Maintenance Priority Distribution"
)

priority_counts = (
    df["Reasoning_Priority"]
    .value_counts()
)

fig1, ax1 = plt.subplots()

ax1.pie(
    priority_counts.values,
    labels=priority_counts.index,
    autopct="%1.1f%%",
    wedgeprops={"width": 0.4}
)

st.pyplot(fig1)

if SAVE_FIGURES:
    fig1.savefig(
        FIGURE_DIR /
        "priority_distribution_donut.png",
        bbox_inches="tight"
    )

# --------------------------------------------------
# Confidence Distribution
# --------------------------------------------------

st.subheader(
    "Decision Confidence Distribution"
)

confidence_counts = (
    df["Decision_Confidence"]
    .value_counts()
)

fig2, ax2 = plt.subplots()

ax2.pie(
    confidence_counts.values,
    labels=confidence_counts.index,
    autopct="%1.1f%%",
    wedgeprops={"width": 0.4}
)

st.pyplot(fig2)

if SAVE_FIGURES:
    fig2.savefig(
        FIGURE_DIR /
        "reasoning_confidence_distribution.png",
        bbox_inches="tight"
    )

# --------------------------------------------------
# Priority vs Confidence
# --------------------------------------------------

st.subheader(
    "Priority vs Confidence Matrix"
)

cross_tab = (
    df.groupby(
        [
            "Reasoning_Priority",
            "Decision_Confidence"
        ]
    )
    .size()
    .unstack(fill_value=0)
)

st.dataframe(
    cross_tab,
    width="stretch"
)

# --------------------------------------------------
# Critical Decisions
# --------------------------------------------------

st.subheader(
    "Critical Maintenance Decisions"
)

critical_df = df[
    df["Reasoning_Priority"]
    == "CRITICAL"
]

critical_columns = [
    "Predicted_RUL",
    "Risk_Score",
    "Decision_Confidence",
    "Decision_Rationale"
]

st.dataframe(
    critical_df[
        critical_columns
    ],
    width="stretch"
)

# --------------------------------------------------
# Sample Decisions
# --------------------------------------------------

st.subheader(
    "Sample Decision Rationales"
)

sample_columns = [
    "Predicted_RUL",
    "Risk_Category",
    "Decision_Confidence",
    "Reasoning_Priority",
    "Decision_Rationale"
]

st.dataframe(
    df[
        sample_columns
    ].head(20),
    width="stretch"
)

# --------------------------------------------------
# Interpretation
# --------------------------------------------------

st.subheader(
    "Reasoning Layer Interpretation"
)

st.info(
    """
    The reasoning layer transforms prediction,
    uncertainty, and risk information into
    actionable maintenance priorities.

    Unlike a standalone predictive model,
    the reasoning layer provides transparent
    decision support through:

    • Maintenance prioritization

    • Human-readable rationale generation

    • Confidence-aware decision making

    • Explainable maintenance recommendations
    """
)