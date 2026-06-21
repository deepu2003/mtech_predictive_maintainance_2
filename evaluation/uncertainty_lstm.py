import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import load_model

from preprocessing.load_data import load_cmapss_data

# =========================================================
# DATASET SELECTION
# =========================================================

DATASET = "FD004"

import os

RESULTS_DIR = f"results/{DATASET.lower()}"

os.makedirs(
    f"{RESULTS_DIR}/metrics",
    exist_ok=True
)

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

print("Feature count:", len(feature_cols))
print("\nFeature Names:")
print(feature_cols)

print("\nFeature Count:")
print(len(feature_cols))


# =========================================================
# FIT SCALER ON TRAINING DATA
# =========================================================

scaler = MinMaxScaler()

scaler.fit(train_df[feature_cols])

print("Scaler fitted on training data")


# =========================================================
# GENERATE TEST WINDOWS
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

    # Use LAST window only
    last_window = engine_scaled[-window_size:]

    # Skip engines shorter than window size
    if len(last_window) < window_size:
        continue

    X_test.append(last_window)

    # True RUL from NASA file
    y_test.append(
        rul_df.iloc[idx, 0]
    )

X_test = np.array(X_test)
y_test = np.array(y_test)

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)


# =========================================================
# LOAD MODEL
# =========================================================

model = load_model(
    f"saved_models/{DATASET}_lstm_final.keras"
)

print("Model loaded successfully")

# =========================================================
# DETERMINISTIC EVALUATION
# =========================================================

det_pred = model.predict(X_test).flatten()

det_mae = mean_absolute_error(
    y_test,
    det_pred
)

det_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        det_pred
    )
)

print("\nDeterministic Metrics")
print(det_mae)
print(det_rmse)


# =========================================================
# MONTE CARLO DROPOUT
# =========================================================

mc_runs = 100

predictions = []

for i in range(mc_runs):

    preds = model(
        X_test,
        training=True
    ).numpy()

    predictions.append(
        preds.flatten()
    )

    if (i + 1) % 10 == 0:
        print(
            f"Completed {i+1}/{mc_runs} runs"
        )

predictions = np.array(
    predictions
)

print(
    "\nPredictions shape:",
    predictions.shape
)

# ---------------------------------------------------------

mean_predictions = np.mean(
    predictions,
    axis=0
)

std_predictions = np.std(
    predictions,
    axis=0
)

print(
    "\nMC Dropout completed"
)


# =========================================================
# EVALUATION
# =========================================================

mae = mean_absolute_error(
    y_test,
    mean_predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        mean_predictions
    )
)

avg_uncertainty = np.mean(
    std_predictions
)

max_uncertainty = np.max(
    std_predictions
)

min_uncertainty = np.min(
    std_predictions
)

print("\n========== UNCERTAINTY ==========")
print(
    f"Average Std Dev : {avg_uncertainty:.4f}"
)
print(
    f"Minimum Std Dev : {min_uncertainty:.4f}"
)
print(
    f"Maximum Std Dev : {max_uncertainty:.4f}"
)
print("=================================\n")

print("\n========== RESULTS ==========")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print("=============================\n")

results_df = pd.DataFrame({

    "True_RUL": y_test,

    "Predicted_RUL": mean_predictions,

    "Uncertainty": std_predictions

})

# =========================================================
# ABSOLUTE ERROR
# =========================================================

results_df["Absolute_Error"] = (
    results_df["True_RUL"]
    - results_df["Predicted_RUL"]
).abs()

# =========================================================
# CORRELATION
# =========================================================

correlation = results_df[
    "Uncertainty"
].corr(
    results_df[
        "Absolute_Error"
    ]
)

print(
    f"\nCorrelation (Uncertainty vs Error): {correlation:.4f}"
)

# =========================================================
# COMPOSITE RISK SCORE
# =========================================================

# Failure proximity
max_rul = np.max(mean_predictions)

failure_proximity = (
    1 - (mean_predictions / max_rul)
)

# Normalize uncertainty
uncertainty_score = (
    std_predictions /
    np.max(std_predictions)
)

# Composite Risk Score
risk_score_raw = (
    failure_proximity *
    (1 + uncertainty_score)
)

risk_score = (
    risk_score_raw /
    np.max(risk_score_raw)
)

results_df["Risk_Score"] = risk_score

# # =========================================================
# # RISK DISTRIBUTION
# # =========================================================

# print("\n========== RISK DISTRIBUTION ==========")

# print(
#     results_df["Risk_Score"]
#     .describe()
# )

# print("=======================================\n")

# print("\n========== RISK SCORE ==========")

# print(
#     "Min Risk :",
#     np.min(risk_score)
# )

# print(
#     "Max Risk :",
#     np.max(risk_score)
# )

# print(
#     "Mean Risk:",
#     np.mean(risk_score)
# )

print("\n========== RISK SCORE ==========")

print(
    "Min Risk :",
    np.min(risk_score)
)

print(
    "Max Risk :",
    np.max(risk_score)
)

print(
    "Mean Risk:",
    np.mean(risk_score)
)

print(
    "\n25%:",
    np.percentile(risk_score, 25)
)

print(
    "50%:",
    np.percentile(risk_score, 50)
)

print(
    "75%:",
    np.percentile(risk_score, 75)
)

print(
    "90%:",
    np.percentile(risk_score, 90)
)

print("===============================\n")

# =========================================================
# RISK CATEGORIES
# =========================================================

q25 = np.percentile(
    risk_score,
    25
)

q75 = np.percentile(
    risk_score,
    75
)

print("\n========== THRESHOLDS ==========")
print("Q25 =", q25)
print("Q75 =", q75)
print("===============================\n")


def risk_category(score):

    if score < q25:
        return "Low"

    elif score < q75:
        return "Medium"

    else:
        return "High"


# Apply categories
results_df["Risk_Category"] = (
    results_df["Risk_Score"]
    .apply(risk_category)
)


print(
    "\n========== CATEGORY COUNTS =========="
)

print(
    results_df["Risk_Category"]
    .value_counts()
)

print(
    "=====================================\n"
)

# =========================================================
# RECOMMENDATIONS
# =========================================================

def maintenance_action(category):

    if category == "Low":

        return (
            "Continue normal operation"
        )

    elif category == "Medium":

        return (
            "Schedule preventive inspection"
        )

    else:

        return (
            "Immediate maintenance attention recommended"
        )


results_df["Recommendation"] = (
    results_df["Risk_Category"]
    .apply(
        maintenance_action
    )
)

# =========================================================
# TOP RISK CASES
# =========================================================

# print("\n========== TOP 10 HIGHEST RISK ENGINES ==========\n")

# print(
#     results_df[
#         [
#             "True_RUL",
#             "Predicted_RUL",
#             "Uncertainty",
#             "Risk_Score",
#             "Risk_Category",
#             "Recommendation"
#         ]
#     ]
#     .sort_values(
#         "Risk_Score",
#         ascending=False
#     )
#     .head(10)
# )

# print("\n===============================================\n")

# =========================================================
# RISK VALIDATION
# =========================================================

from scipy.stats import spearmanr

error = np.abs(
    y_test - mean_predictions
)

corr_risk_rul, _ = spearmanr(
    risk_score,
    y_test
)

corr_risk_error, _ = spearmanr(
    risk_score,
    error
)

print("\n========== RISK VALIDATION ==========")

print(
    f"Risk vs Actual RUL : {corr_risk_rul:.4f}"
)

print(
    f"Risk vs Error      : {corr_risk_error:.4f}"
)

print("=====================================\n")

# =========================================================
# SAVE METRICS
# =========================================================

metrics_df = pd.DataFrame({
    "Metric": [
        "MAE",
        "RMSE",
        "Avg_Uncertainty",
        "Uncertainty_Error_Correlation",
        "Risk_RUL_Correlation",
        "Risk_Error_Correlation"
    ],
    "Value": [
        mae,
        rmse,
        avg_uncertainty,
        correlation,
        corr_risk_rul,
        corr_risk_error
    ]
})

metrics_df.to_csv(
    f"{RESULTS_DIR}/metrics/final_metrics.csv",
    index=False
)

print(
    "Saved: results/metrics/final_metrics.csv"
)

# =========================================================
# SAVE RESULTS
# =========================================================

results_df.to_csv(
    f"{RESULTS_DIR}/uncertainty_results.csv",
    index=False
)

print(
    "Saved: results/uncertainty_results.csv"
)