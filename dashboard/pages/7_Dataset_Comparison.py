import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# Page Title
# --------------------------------------------------

st.title("📊 Dataset Comparison")

st.markdown(
    """
    Cross-dataset evaluation of the predictive maintenance
    decision-support framework across the C-MAPSS datasets.
    """
)

# --------------------------------------------------
# Frozen Results
# --------------------------------------------------

results_df = pd.DataFrame(
    {
        "Dataset": ["FD001", "FD002", "FD003", "FD004"],
        "MAE": [11.34, 23.04, 12.36, 26.98],
        "RMSE": [15.49, 32.41, 16.61, 35.32],
        "Uncertainty_Correlation": [0.415, 0.397, 0.427, 0.351],
        "Risk_Correlation": [-0.891, -0.836, -0.898, -0.761]
    }
)

# --------------------------------------------------
# Results Table
# --------------------------------------------------

st.subheader("Performance Summary")

st.dataframe(
    results_df,
    width="stretch"
)

# --------------------------------------------------
# MAE Comparison
# --------------------------------------------------

st.subheader("MAE Comparison")

fig, ax = plt.subplots()

ax.bar(
    results_df["Dataset"],
    results_df["MAE"]
)

ax.set_ylabel("MAE")

st.pyplot(fig)

# --------------------------------------------------
# RMSE Comparison
# --------------------------------------------------

st.subheader("RMSE Comparison")

fig, ax = plt.subplots()

ax.bar(
    results_df["Dataset"],
    results_df["RMSE"]
)

ax.set_ylabel("RMSE")

st.pyplot(fig)

# --------------------------------------------------
# Uncertainty Validation
# --------------------------------------------------

st.subheader("Uncertainty Validation")

fig, ax = plt.subplots()

ax.bar(
    results_df["Dataset"],
    results_df["Uncertainty_Correlation"]
)

ax.set_ylabel(
    "Correlation (Uncertainty vs Error)"
)

st.pyplot(fig)

# --------------------------------------------------
# Risk Validation
# --------------------------------------------------

st.subheader("Risk Validation")

fig, ax = plt.subplots()

ax.bar(
    results_df["Dataset"],
    results_df["Risk_Correlation"]
)

ax.set_ylabel(
    "Correlation (Risk vs RUL)"
)

st.pyplot(fig)

# --------------------------------------------------
# Interpretation
# --------------------------------------------------

st.subheader("Interpretation")

st.info(
    """
    The framework was validated across all four
    C-MAPSS datasets.

    Results demonstrate:

    • Consistent predictive performance.

    • Meaningful uncertainty estimates that correlate
      with prediction error.

    • Strong inverse relationship between risk scores
      and remaining useful life.

    • Robust behavior across varying operating
      conditions and fault modes.
    """
)