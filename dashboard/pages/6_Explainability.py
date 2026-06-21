import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path

from utils.data_loader import (
    load_feature_importance
)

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
    "FD001"
)

model_key = st.session_state.get(
    "selected_model",
    "lstm"
)

model_name = st.session_state.get(
    "selected_model_name",
    "LSTM"
)

# --------------------------------------------------
# Handle All
# --------------------------------------------------

if dataset_name == "All":

    st.title("🔍 Explainability Analysis")

    st.warning(
        "Feature importance is dataset-specific. "
        "Please select FD001, FD002, FD003, or FD004."
    )

    st.stop()

# --------------------------------------------------
# Load Data
# --------------------------------------------------

df = load_feature_importance(
    dataset_name, model_key
)

if df.empty:
    st.error(
        "Feature importance data not found."
    )
    st.stop()

# --------------------------------------------------
# Sort
# --------------------------------------------------

df = df.sort_values(
    by="Importance",
    ascending=False
)

# --------------------------------------------------
# Title
# --------------------------------------------------

st.title("🔍 Explainability Analysis")

st.markdown(
    f"Currently viewing: **{dataset_name}** | Model: **{model_name}**"
)

# --------------------------------------------------
# KPI Metrics
# --------------------------------------------------

top_feature = df.iloc[0]["Feature"]

top_importance = (
    df.iloc[0]["Importance"]
)

num_features = len(df)

avg_importance = (
    df["Importance"]
    .mean()
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Top Feature",
    top_feature
)

col2.metric(
    "Top Importance",
    f"{top_importance:.3f}"
)

col3.metric(
    "Total Features",
    num_features
)

col4.metric(
    "Average Importance",
    f"{avg_importance:.3f}"
)

st.divider()

# --------------------------------------------------
# Top 15 Features
# --------------------------------------------------

st.subheader(
    "Top 15 Most Influential Features"
)

top15 = df.head(15)

fig, ax = plt.subplots(
    figsize=(8, 6)
)

ax.barh(
    top15["Feature"],
    top15["Importance"]
)

ax.set_xlabel(
    "Mean SHAP Importance"
)

ax.set_ylabel(
    "Feature"
)

ax.invert_yaxis()

st.pyplot(fig)

if SAVE_FIGURES:
    fig.savefig(
        FIGURE_DIR /
        f"{dataset_name}_feature_importance.png",
        bbox_inches="tight"
    )

# --------------------------------------------------
# Top 10 Sensors
# --------------------------------------------------

st.subheader(
    "Top 10 Sensor Ranking"
)

st.dataframe(
    df.head(10),
    width="stretch"
)

# --------------------------------------------------
# Full Ranking
# --------------------------------------------------

st.subheader(
    "Complete Feature Ranking"
)

st.dataframe(
    df,
    width="stretch"
)

# --------------------------------------------------
# Interpretation
# --------------------------------------------------

st.subheader(
    "Explainability Interpretation"
)

st.info(
    """
    SHAP (SHapley Additive exPlanations)
    quantifies the contribution of each
    sensor feature to Remaining Useful Life
    prediction.

    Features with higher importance values
    have greater influence on model output.

    This enables maintenance engineers to
    understand which sensor measurements are
    driving degradation predictions and
    improves transparency of the decision-
    support framework.
    """
)

# --------------------------------------------------
# Key Insight
# --------------------------------------------------

st.subheader(
    "Key Insight"
)

st.success(
    f"""
    For {dataset_name},
    the most influential feature is
    '{top_feature}' with an importance
    score of {top_importance:.3f}.

    This feature contributes most strongly
    to Remaining Useful Life estimation.
    """
)