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

st.title("⚠️ Risk Assessment")

st.markdown(
    f"Currently viewing: **{dataset_name}** | Model: **{model_name}**"
)

if df.empty:
    st.error("No data available.")
    st.stop()

# --------------------------------------------------
# Metrics
# --------------------------------------------------

avg_risk = df["Risk_Score"].mean()

high_risk = (
    df["Risk_Category"]
    .str.lower()
    .eq("high")
    .sum()
)

medium_risk = (
    df["Risk_Category"]
    .str.lower()
    .eq("medium")
    .sum()
)

low_risk = (
    df["Risk_Category"]
    .str.lower()
    .eq("low")
    .sum()
)

risk_rul_corr = (
    df["Risk_Score"]
    .corr(df["Predicted_RUL"])
)

# --------------------------------------------------
# KPI Cards
# --------------------------------------------------

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Avg Risk",
    f"{avg_risk:.3f}"
)

col2.metric(
    "High Risk",
    high_risk
)

col3.metric(
    "Medium Risk",
    medium_risk
)

col4.metric(
    "Low Risk",
    low_risk
)

col5.metric(
    "Risk-RUL Corr",
    f"{risk_rul_corr:.3f}"
)

st.divider()

# --------------------------------------------------
# Risk Distribution Donut
# --------------------------------------------------

st.subheader(
    "Risk Category Distribution"
)

risk_counts = (
    df["Risk_Category"]
    .value_counts()
)

fig1, ax1 = plt.subplots()

ax1.pie(
    risk_counts.values,
    labels=risk_counts.index,
    autopct="%1.1f%%",
    wedgeprops={"width": 0.4}
)

st.pyplot(fig1)

if SAVE_FIGURES:
    fig1.savefig(
        FIGURE_DIR /
        "risk_distribution_donut.png",
        bbox_inches="tight"
    )

# --------------------------------------------------
# Risk Histogram
# --------------------------------------------------

st.subheader(
    "Risk Score Distribution"
)

fig2, ax2 = plt.subplots()

ax2.hist(
    df["Risk_Score"],
    bins=20
)

ax2.set_xlabel(
    "Risk Score"
)

ax2.set_ylabel(
    "Count"
)

st.pyplot(fig2)

if SAVE_FIGURES:
    fig2.savefig(
        FIGURE_DIR /
        "risk_score_histogram.png",
        bbox_inches="tight"
    )

# --------------------------------------------------
# Validation Plot
# --------------------------------------------------

st.subheader(
    "Risk Score vs Predicted RUL"
)

fig3, ax3 = plt.subplots()

ax3.scatter(
    df["Predicted_RUL"],
    df["Risk_Score"]
)

ax3.set_xlabel(
    "Predicted RUL"
)

ax3.set_ylabel(
    "Risk Score"
)

ax3.set_title(
    f"Correlation = {risk_rul_corr:.3f}"
)

st.pyplot(fig3)

if SAVE_FIGURES:
    fig3.savefig(
        FIGURE_DIR /
        "risk_vs_rul.png",
        bbox_inches="tight"
    )

# --------------------------------------------------
# Highest Risk Cases
# --------------------------------------------------

st.subheader(
    "Highest Risk Engines"
)

top_risk = df.sort_values(
    by="Risk_Score",
    ascending=False
)

columns_to_show = [
    "Predicted_RUL",
    "Risk_Score",
    "Risk_Category",
    "Decision_Confidence",
    "Recommendation"
]

st.dataframe(
    top_risk[
        columns_to_show
    ].head(20),
    width="stretch"
)

# --------------------------------------------------
# Interpretation
# --------------------------------------------------

st.subheader(
    "Risk Layer Interpretation"
)

st.info(
    """
    The composite risk score increases as
    remaining useful life decreases.

    Strong negative correlations between
    risk score and predicted RUL indicate
    that the risk assessment module behaves
    consistently with degradation severity.

    This layer transforms prediction outputs
    into operationally meaningful maintenance
    risk levels.
    """
)