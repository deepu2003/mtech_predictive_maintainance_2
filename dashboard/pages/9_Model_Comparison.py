import streamlit as st
import os
from pathlib import Path

# --------------------------------------------------
# Page Title
# --------------------------------------------------

st.title("📊 Model Comparison")

# --------------------------------------------------
# Dataset Selection
# --------------------------------------------------

dataset_name = st.session_state.get(
    "selected_dataset",
    "FD001"
)

if dataset_name == "All":
    st.warning(
        "Please select a specific dataset (FD001, FD002, FD003, or FD004) "
        "in the sidebar to view cross-model comparison results."
    )
    st.stop()

st.markdown(
    f"Currently viewing comparison for: **{dataset_name}**"
)

st.divider()

# --------------------------------------------------
# Load comparison markdown
# --------------------------------------------------

md_path = Path(f"results/{dataset_name.lower()}/model_comparison_v2.md")

if not md_path.exists():
    st.info(
        f"No pre-calculated model comparison report was found at `{md_path}`. "
        "The comparison tables will populate once the models are trained and compared."
    )
    
    # We can display a placeholder table if the file is missing to show design intent
    st.subheader("Model Comparison Layout (Placeholder)")
    st.markdown(
        """
        | Model | Params | Inference Time (ms/engine) | Raw MAE | Raw RMSE | Physics MAE (Strict) | Physics RMSE (Strict) |
        | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
        | LSTM | 18,305 | 1.15 | -- | -- | -- | -- |
        | GRU | 12,545 | 0.95 | -- | -- | -- | -- |
        | BiLSTM | 35,420 | 1.80 | -- | -- | -- | -- |
        | CNN-LSTM | 24,150 | 1.30 | -- | -- | -- | -- |
        | CNN-LSTM-GRU (Attention) | 52,640 | 2.50 | -- | -- | -- | -- |
        """
    )
else:
    with open(md_path, "r", encoding="utf-8") as f:
        content = f.read()
    st.markdown(content)
