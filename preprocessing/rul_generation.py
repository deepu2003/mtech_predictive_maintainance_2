import pandas as pd

from load_data import load_fd001_data


# Load dataset
train_df, test_df, rul_df = load_fd001_data(
    "data/raw/FD001/train_FD001.txt",
    "data/raw/FD001/test_FD001.txt",
    "data/raw/FD001/RUL_FD001.txt"
)


# Find maximum cycle for each engine
max_cycle = train_df.groupby('engine_id')['cycle'].max()


# Merge max cycle into training dataframe
train_df = train_df.merge(
    max_cycle.rename('max_cycle'),
    on='engine_id'
)


# Generate RUL
train_df['RUL'] = (
    train_df['max_cycle']
    - train_df['cycle']
)


# Apply RUL capping
train_df['RUL'] = train_df['RUL'].clip(upper=125)


# Display results
print(train_df[['engine_id', 'cycle', 'max_cycle', 'RUL']].head(20))
print(train_df[['engine_id', 'cycle', 'RUL']].tail(20))