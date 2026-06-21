import streamlit as st

from utils.data_loader import get_reasoning_data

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

st.title("🔧 Maintenance Recommendations")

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
# Recommendation Counts
# --------------------------------------------------

recommendation_counts = (
    df["Recommendation"]
    .value_counts()
)

st.subheader(
    "Recommendation Distribution"
)

st.bar_chart(
    recommendation_counts
)

# --------------------------------------------------
# Priority-Based Summary
# --------------------------------------------------

st.subheader(
    "Maintenance Priority Summary"
)

priority_summary = (
    df["Reasoning_Priority"]
    .value_counts()
    .sort_index()
)

st.dataframe(
    priority_summary,
    width="stretch"
)

# --------------------------------------------------
# Critical Actions
# --------------------------------------------------

st.subheader(
    "Critical Maintenance Actions"
)

critical_df = df[
    df["Reasoning_Priority"]
    == "CRITICAL"
]

critical_columns = [
    "Predicted_RUL",
    "Risk_Score",
    "Decision_Confidence",
    "Recommendation",
    "Decision_Rationale"
]

st.dataframe(
    critical_df[
        critical_columns
    ],
    width="stretch"
)

# --------------------------------------------------
# High Priority Actions
# --------------------------------------------------

st.subheader(
    "High Priority Maintenance Actions"
)

high_df = df[
    df["Reasoning_Priority"]
    == "HIGH"
]

st.dataframe(
    high_df[
        critical_columns
    ],
    width="stretch"
)

# --------------------------------------------------
# Recommended Actions Overview
# --------------------------------------------------

st.subheader(
    "Decision Support Overview"
)

st.info(
    """
    CRITICAL:
    Immediate maintenance intervention required.

    HIGH:
    Maintenance scheduling should be prioritized.

    MEDIUM:
    Preventive inspection recommended.

    LOW:
    Continue routine monitoring.
    """
)

# --------------------------------------------------
# Sample Decision Rationales
# --------------------------------------------------

st.subheader(
    "Sample Decision Rationales"
)

rationale_columns = [
    "Reasoning_Priority",
    "Decision_Confidence",
    "Decision_Rationale"
]

st.dataframe(
    df[
        rationale_columns
    ].drop_duplicates(),
    width="stretch"
)