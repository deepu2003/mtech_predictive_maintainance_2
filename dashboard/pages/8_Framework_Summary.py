import streamlit as st

# --------------------------------------------------
# Page Title
# --------------------------------------------------

st.title("🏗️ Framework Summary")

st.markdown(
    """
    Explainable and Uncertainty-Aware Predictive
    Maintenance Decision Support Framework
    """
)

st.divider()

# --------------------------------------------------
# Framework Architecture
# --------------------------------------------------

st.subheader("Framework Architecture")

st.code(
"""
Sensor Data
    ↓
Data Preprocessing
    ↓
LSTM RUL Prediction
    ↓
SHAP Explainability
    ↓
MC Dropout Uncertainty Estimation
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

# --------------------------------------------------
# Module Status
# --------------------------------------------------

st.subheader("Framework Components")

col1, col2 = st.columns(2)

with col1:

    st.success("✓ Data Preprocessing")

    st.success("✓ LSTM Prediction")

    st.success("✓ SHAP Explainability")

    st.success("✓ Uncertainty Estimation")

with col2:

    st.success("✓ Risk Assessment")

    st.success("✓ Reasoning Layer")

    st.success("✓ Recommendation Engine")

    st.success("✓ Dashboard Interface")

st.divider()

# --------------------------------------------------
# Core Contributions
# --------------------------------------------------

st.subheader("Core Contributions")

st.info(
    """
    1. Remaining Useful Life Prediction using LSTM.

    2. SHAP-based model explainability.

    3. MC Dropout uncertainty estimation.

    4. Composite risk scoring framework.

    5. Rule-based maintenance reasoning layer.

    6. Maintenance recommendation engine.

    7. Integrated decision-support dashboard.
    """
)

# --------------------------------------------------
# Validation Summary
# --------------------------------------------------

st.subheader("Validation Summary")

st.markdown(
    """
    **FD001**

    - MAE: 11.34
    - RMSE: 15.49
    - Uncertainty Correlation: 0.415
    - Risk Correlation: -0.891

    **FD002**

    - MAE: 23.04
    - RMSE: 32.41
    - Uncertainty Correlation: 0.397
    - Risk Correlation: -0.836

    **FD003**

    - MAE: 12.36
    - RMSE: 16.61
    - Uncertainty Correlation: 0.427
    - Risk Correlation: -0.898

    **FD004**

    - MAE: 26.98
    - RMSE: 35.32
    - Uncertainty Correlation: 0.351
    - Risk Correlation: -0.761
    """
)

st.divider()

# --------------------------------------------------
# Key Outcomes
# --------------------------------------------------

st.subheader("Key Outcomes")

st.success(
    """
    The framework provides transparent and
    confidence-aware maintenance decision support
    by integrating prediction, explainability,
    uncertainty estimation, risk assessment,
    reasoning, and maintenance recommendation.
    """
)

# --------------------------------------------------
# Publication Positioning
# --------------------------------------------------

st.subheader("Research Positioning")

st.warning(
    """
    This work is positioned as an explainable and
    uncertainty-aware maintenance decision-support
    framework rather than a standalone prediction
    model.

    The primary contribution is the integration
    of prediction, confidence estimation,
    risk assessment, reasoning, and maintenance
    recommendation into a unified framework.
    """
)