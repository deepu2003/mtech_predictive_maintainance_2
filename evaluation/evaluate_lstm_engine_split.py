import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import load_model

from preprocessing.load_data import load_fd001_data


# =========================================================
# LOAD DATA
# =========================================================

train_df, test_df, rul_df = load_fd001_data(
    "data/raw/FD001/train_FD001.txt",
    "data/raw/FD001/test_FD001.txt",
    "data/raw/FD001/RUL_FD001.txt"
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
    "saved_models/lstm_engine_split_best.keras"
)

print("Model loaded successfully")


# =========================================================
# PREDICTION
# =========================================================

y_pred = model.predict(X_test)

y_pred = y_pred.flatten()

print("Prediction completed")


# =========================================================
# EVALUATION
# =========================================================

mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)

print("\n========== RESULTS ==========")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print("=============================\n")