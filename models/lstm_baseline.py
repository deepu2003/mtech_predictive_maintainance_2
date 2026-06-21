import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

from preprocessing.load_data import load_fd001_data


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
# WINDOW GENERATION
# =========================

window_size = 30

X_train = []
y_train = []

for engine_id in train_df['engine_id'].unique():

    engine_data = train_df[
        train_df['engine_id'] == engine_id
    ]

    engine_scaled = scaler.transform(
        engine_data[feature_cols]
    )

    engine_rul = engine_data['RUL'].values

    for i in range(len(engine_data) - window_size):

        X_train.append(
            engine_scaled[i:i + window_size]
        )

        y_train.append(
            engine_rul[i + window_size]
        )


X_train = np.array(X_train)
y_train = np.array(y_train)


# =========================
# TRAIN VALIDATION SPLIT
# =========================

X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42
)


# =========================
# BUILD LSTM MODEL
# =========================

model = Sequential([

    LSTM(
        64,
        input_shape=(30, 24)
    ),

    Dropout(0.2),

    Dense(1)
])


# =========================
# COMPILE MODEL
# =========================

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae']
)


# =========================
# MODEL SUMMARY
# =========================

model.summary()


# =========================
# TRAIN MODEL
# =========================

history = model.fit(

    X_train_split,
    y_train_split,

    validation_data=(
        X_val_split,
        y_val_split
    ),

    epochs=10,
    batch_size=32,

    verbose=1
)


# =========================
# SAVE MODEL
# =========================

model.save(
    "saved_models/lstm_baseline.keras"
)


print("\nModel training complete.")