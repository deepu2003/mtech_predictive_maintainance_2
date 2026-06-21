import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from load_data import load_fd001_data


train_df, test_df, rul_df = load_fd001_data(
    "data/raw/FD001/train_FD001.txt",
    "data/raw/FD001/test_FD001.txt",
    "data/raw/FD001/RUL_FD001.txt"
)


# Select sensor columns
sensor_cols = [col for col in train_df.columns if 'sensor' in col]


# Variance analysis
sensor_variance = train_df[sensor_cols].var().sort_values()

print(sensor_variance)


# Plot variances
plt.figure(figsize=(12, 6))
sns.barplot(
    x=sensor_variance.index,
    y=sensor_variance.values
)

plt.xticks(rotation=90)
plt.title("Sensor Variance Analysis")
plt.tight_layout()
plt.show()
