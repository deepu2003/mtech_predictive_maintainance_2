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

st.title("📈 Uncertainty Analysis")

st.markdown(
    f"Currently viewing: **{dataset_name}** | Model: **{model_name}**"
)

if df.empty:
    st.error("No data available.")
    st.stop()

# --------------------------------------------------
# KPI Metrics
# --------------------------------------------------

avg_uncertainty = df["Uncertainty"].mean()

max_uncertainty = df["Uncertainty"].max()

min_uncertainty = df["Uncertainty"].min()

high_confidence = (
    df["Decision_Confidence"]
    .eq("HIGH")
    .sum()
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Average Uncertainty",
    f"{avg_uncertainty:.2f}"
)

col2.metric(
    "Maximum Uncertainty",
    f"{max_uncertainty:.2f}"
)

col3.metric(
    "Minimum Uncertainty",
    f"{min_uncertainty:.2f}"
)

col4.metric(
    "High Confidence Cases",
    high_confidence
)

st.divider()

# --------------------------------------------------
# Confidence Distribution Donut
# --------------------------------------------------

st.subheader(
    "Decision Confidence Distribution"
)

confidence_counts = (
    df["Decision_Confidence"]
    .value_counts()
)

fig1, ax1 = plt.subplots()

ax1.pie(
    confidence_counts.values,
    labels=confidence_counts.index,
    autopct="%1.1f%%",
    wedgeprops={"width": 0.4}
)

st.pyplot(fig1)

if SAVE_FIGURES:
    fig1.savefig(
        FIGURE_DIR /
        "confidence_distribution_donut.png",
        bbox_inches="tight"
    )

# --------------------------------------------------
# Uncertainty Histogram
# --------------------------------------------------

st.subheader(
    "Uncertainty Distribution"
)

fig2, ax2 = plt.subplots()

ax2.hist(
    df["Uncertainty"],
    bins=20
)

ax2.set_xlabel(
    "Uncertainty"
)

ax2.set_ylabel(
    "Count"
)

st.pyplot(fig2)

if SAVE_FIGURES:
    fig2.savefig(
        FIGURE_DIR /
        "uncertainty_histogram.png",
        bbox_inches="tight"
    )

# --------------------------------------------------
# Uncertainty vs Predicted RUL
# --------------------------------------------------

st.subheader(
    "Uncertainty vs Predicted RUL"
)

fig3, ax3 = plt.subplots()

ax3.scatter(
    df["Predicted_RUL"],
    df["Uncertainty"]
)

ax3.set_xlabel(
    "Predicted RUL"
)

ax3.set_ylabel(
    "Uncertainty"
)

st.pyplot(fig3)

if SAVE_FIGURES:
    fig3.savefig(
        FIGURE_DIR /
        "uncertainty_vs_rul.png",
        bbox_inches="tight"
    )

# --------------------------------------------------
# Highest Uncertainty Cases
# --------------------------------------------------

st.subheader(
    "Highest Uncertainty Cases"
)

high_uncertainty = df.sort_values(
    by="Uncertainty",
    ascending=False
)

columns_to_show = [
    "Predicted_RUL",
    "Uncertainty",
    "Decision_Confidence",
    "Risk_Category",
    "Reasoning_Priority"
]

st.dataframe(
    high_uncertainty[
        columns_to_show
    ].head(20),
    width="stretch"
)

# --------------------------------------------------
# Interpretation
# --------------------------------------------------

st.subheader(
    "Uncertainty Layer Interpretation"
)

st.info(
    """
    MC Dropout is used to estimate predictive
    uncertainty.

    Lower uncertainty corresponds to higher
    confidence in Remaining Useful Life estimates.

    Confidence categories are derived using
    percentile-based thresholds computed from
    the uncertainty distribution.

    This enables confidence-aware maintenance
    decision support rather than relying solely
    on point predictions.
    """
)