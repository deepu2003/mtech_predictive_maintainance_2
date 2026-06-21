import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler

from load_data import load_fd001_data


# =========================
# LOAD DATASET
# =========================

train_df, test_df, rul_df = load_fd001_data(
    "data/raw/FD001/train_FD001.txt",
    "data/raw/FD001/test_FD001.txt",
    "data/raw/FD001/RUL_FD001.txt"
)


# =========================
# GENERATE RUL
# =========================

max_cycle = train_df.groupby('engine_id')['cycle'].max()

train_df = train_df.merge(
    max_cycle.rename('max_cycle'),
    on='engine_id'
)

train_df['RUL'] = (
    train_df['max_cycle']
    - train_df['cycle']
)

train_df['RUL'] = train_df['RUL'].clip(upper=125)


# =========================
# FEATURE SELECTION
# =========================

feature_cols = [
    col for col in train_df.columns
    if col not in [
        'engine_id',
        'cycle',
        'RUL',
        'max_cycle'
    ]
]


# =========================
# SCALING
# =========================

scaler = MinMaxScaler()

scaler.fit(train_df[feature_cols])

train_scaled = scaler.transform(
    train_df[feature_cols]
)


# =========================
# WINDOW PARAMETERS
# =========================

window_size = 30


# =========================
# CREATE SEQUENCES
# =========================

X_train = []
y_train = []


# Process EACH engine separately
for engine_id in train_df['engine_id'].unique():

    engine_data = train_df[
        train_df['engine_id'] == engine_id
    ]

    engine_scaled = scaler.transform(
        engine_data[feature_cols]
    )

    engine_rul = engine_data['RUL'].values

    # Generate sliding windows
    for i in range(len(engine_data) - window_size):

        X_train.append(
            engine_scaled[i:i + window_size]
        )

        y_train.append(
            engine_rul[i + window_size]
        )


# Convert to numpy arrays
X_train = np.array(X_train)
y_train = np.array(y_train)


# =========================
# DISPLAY RESULTS
# =========================

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

print("\nExample sequence shape:")
print(X_train[0].shape)

print("\nExample target:")
print(y_train[0])