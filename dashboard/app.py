import streamlit as st

from utils.data_loader import (
    get_available_datasets
)

# --------------------------------------------------
# Page Config
# --------------------------------------------------

st.set_page_config(
    page_title="Predictive Maintenance Decision Support System",
    page_icon="✈️",
    layout="wide"
)

# --------------------------------------------------
# Header
# --------------------------------------------------

st.title(
    "✈️ Predictive Maintenance Decision Support System"
)

st.markdown(
    """
    This dashboard demonstrates an explainable and
    uncertainty-aware predictive maintenance framework
    for aircraft engine Remaining Useful Life (RUL)
    estimation and maintenance decision support.
    """
)

st.divider()

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.title("Navigation")

selected_dataset = st.sidebar.selectbox(
    "Select Dataset",
    get_available_datasets()
)

# Store globally
st.session_state["selected_dataset"] = selected_dataset

selected_model = st.sidebar.selectbox(
    "Select Model",
    ["LSTM", "GRU", "BiLSTM", "CNN-LSTM", "CNN-LSTM-GRU with Attention"]
)

# Map model names to keys used in files
model_mapping = {
    "LSTM": "lstm",
    "GRU": "gru",
    "BiLSTM": "bilstm",
    "CNN-LSTM": "cnn_lstm",
    "CNN-LSTM-GRU with Attention": "hybrid_attention"
}

st.session_state["selected_model"] = model_mapping[selected_model]
st.session_state["selected_model_name"] = selected_model

st.sidebar.divider()

st.sidebar.markdown("### Available Pages")

st.sidebar.markdown(
    """
    - Overview
    - Risk Assessment
    - Reasoning Layer
    - Recommendations
    - Uncertainty Analysis
    - Explainability
    - Model Comparison
    """
)

st.sidebar.divider()

st.sidebar.markdown(
    f"**Current Dataset:** {selected_dataset}"
)
st.sidebar.markdown(
    f"**Current Model:** {selected_model}"
)

# --------------------------------------------------
# Main Page
# --------------------------------------------------

st.subheader("Framework Architecture")

st.code(
f"""
Sensor Data
    ↓
Data Preprocessing
    ↓
{selected_model} RUL Prediction
    ↓
SHAP Explainability
    ↓
MC Dropout Uncertainty
    ↓
Composite Risk Assessment
    ↓
Rule-Based Reasoning Layer
    ↓
Maintenance Prioritization
    ↓
Maintenance Recommendation
    ↓
Decision Support Dashboard
"""
)

st.info(
    "Use the sidebar to select a dataset/model and "
    "navigate through the dashboard pages."
)

st.success(
    "Prediction, Explainability, Uncertainty Estimation, "
    "Risk Assessment, Reasoning, and Recommendation modules "
    "have been successfully integrated and support multi-model comparative analysis."
)