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
# SELECT FEATURES
# =========================

# Exclude:
# - engine_id (identifier only)
# - cycle (avoid shortcut learning)

feature_cols = [
    col for col in train_df.columns
    if col not in ['engine_id', 'cycle']
]


# =========================
# CREATE SCALER
# =========================

scaler = MinMaxScaler()


# =========================
# FIT ONLY ON TRAINING DATA
# =========================

# IMPORTANT:
# Prevents data leakage

scaler.fit(train_df[feature_cols])


# =========================
# TRANSFORM DATA
# =========================

train_scaled = scaler.transform(
    train_df[feature_cols]
)

test_scaled = scaler.transform(
    test_df[feature_cols]
)


# =========================
# DISPLAY RESULTS
# =========================

print("Feature Count:", len(feature_cols))

print("Train scaled shape:", train_scaled.shape)
print("Test scaled shape:", test_scaled.shape)

print("Minimum value:", train_scaled.min())
print("Maximum value:", train_scaled.max())


# =========================
# VERIFY FEATURE NAMES
# =========================

print("\nFeatures Used:\n")
print(feature_cols)