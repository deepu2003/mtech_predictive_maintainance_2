import os
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

from preprocessing.load_data import load_cmapss_data

# =========================================================
# DATASET SELECTION
# =========================================================

DATASET = "FD004"

RESULTS_DIR = f"results/{DATASET.lower()}"

os.makedirs(
    f"{RESULTS_DIR}/shap",
    exist_ok=True
)

# # =========================================================
# # CREATE OUTPUT FOLDER
# # =========================================================

# os.makedirs("results/shap", exist_ok=True)

# =========================================================
# LOAD DATA
# =========================================================

train_df, test_df, rul_df = load_cmapss_data(
    f"data/raw/{DATASET}/train_{DATASET}.txt",
    f"data/raw/{DATASET}/test_{DATASET}.txt",
    f"data/raw/{DATASET}/RUL_{DATASET}.txt"
)

print("Data loaded successfully")

# =========================================================
# FEATURE SELECTION
# =========================================================

feature_cols = [
    col for col in train_df.columns
    if col not in ["engine_id", "cycle"]
]

print("Feature Count:", len(feature_cols))

# =========================================================
# SCALER
# =========================================================

scaler = MinMaxScaler()
scaler.fit(train_df[feature_cols])

# =========================================================
# BUILD TEST SET
# =========================================================

window_size = 30

X_test = []
y_test = []

engine_ids = test_df["engine_id"].unique()

for idx, engine_id in enumerate(engine_ids):

    engine_data = test_df[
        test_df["engine_id"] == engine_id
    ]

    engine_scaled = scaler.transform(
        engine_data[feature_cols]
    )

    last_window = engine_scaled[-window_size:]

    if len(last_window) < window_size:
        continue

    X_test.append(last_window)
    y_test.append(rul_df.iloc[idx, 0])

X_test = np.array(X_test)

print("X_test shape:", X_test.shape)

# =========================================================
# LOAD FINAL MODEL
# =========================================================

model = load_model(
    f"saved_models/{DATASET}_lstm_best.keras"
)

print("Model loaded successfully")

# =========================================================
# SHAP BACKGROUND + SAMPLE
# =========================================================

background = X_test[:20]

explain_data = X_test[:50]

print("Background shape:", background.shape)
print("Explain shape:", explain_data.shape)

# =========================================================
# SHAP EXPLAINER
# =========================================================

explainer = shap.GradientExplainer(
    model,
    background
)

print("Explainer created")

# =========================================================
# SHAP VALUES
# =========================================================

shap_values = explainer.shap_values(
    explain_data
)

print("SHAP calculation complete")

# =========================================================
# HANDLE OUTPUT FORMAT
# =========================================================

if isinstance(shap_values, list):
    shap_values = shap_values[0]

print("SHAP shape:", shap_values.shape)

# =========================================================
# FIX OUTPUT SHAPE
# =========================================================

shap_values = np.squeeze(
    shap_values,
    axis=-1
)

print("After squeeze:", shap_values.shape)

feature_importance = np.mean(
    np.abs(shap_values),
    axis=(0, 1)
)

print(
    "Feature importance shape:",
    feature_importance.shape
)

print("\nTop 10 Raw Importances:")
print(feature_importance[:10])

# =========================================================
# CREATE DATAFRAME
# =========================================================

importance_df = pd.DataFrame({
    "Feature": feature_cols,
    "Importance": feature_importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop Features:")
print(importance_df.head(10))

# =========================================================
# SAVE CSV
# =========================================================

importance_df.to_csv(
    f"{RESULTS_DIR}/shap/feature_importance.csv",
    index=False
)

# =========================================================
# SHAP SUMMARY PLOT
# =========================================================

# Aggregate over time dimension

shap_summary = np.mean(
    shap_values,
    axis=1
)

feature_summary = np.mean(
    explain_data,
    axis=1
)

plt.figure()

shap.summary_plot(
    shap_summary,
    feature_summary,
    feature_names=feature_cols,
    show=False
)

plt.tight_layout()

plt.savefig(
    f"{RESULTS_DIR}/shap/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    f"{RESULTS_DIR}/shap/shap_summary.png"
)

# =========================================================
# BAR PLOT
# =========================================================

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.gca().invert_yaxis()

plt.title(
    "SHAP Feature Importance"
)

plt.tight_layout()

plt.savefig(
    f"{RESULTS_DIR}/shap/shap_bar.png",
    dpi=300
)

plt.close()

print("\nSaved:")

print(
    f"{RESULTS_DIR}/shap/feature_importance.csv"
)

print(
    f"{RESULTS_DIR}/shap/shap_bar.png"
)

print(
    f"{RESULTS_DIR}/shap/shap_summary.png"
)