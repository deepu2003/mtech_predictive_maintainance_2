import pandas as pd


def load_cmapss_data(train_path, test_path, rul_path):

    train_df = pd.read_csv(train_path, sep=r"\s+", header=None)
    test_df = pd.read_csv(test_path, sep=r"\s+", header=None)
    rul_df = pd.read_csv(rul_path, header=None)

    columns = (
        ['engine_id', 'cycle'] +
        [f'op_setting_{i}' for i in range(1, 4)] +
        [f'sensor_{i}' for i in range(1, 22)]
    )

    train_df.columns = columns
    test_df.columns = columns

    return train_df, test_df, rul_df


if __name__ == "__main__":

    train_df, test_df, rul_df = load_cmapss_data(
        "data/raw/FD001/train_FD001.txt",
        "data/raw/FD001/test_FD001.txt",
        "data/raw/FD001/RUL_FD001.txt"
    )

    print("Train Shape:", train_df.shape)
    print("Test Shape:", test_df.shape)
    print("RUL Shape:", rul_df.shape)

    print(train_df.head())