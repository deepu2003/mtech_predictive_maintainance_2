"""
Dashboard Data Loader

Purpose:
Centralized loading of all dashboard datasets.

Supports:
- FD001
- FD002
- FD003
- FD004
- All Datasets View

Loads:
- reasoning_results_{model}.csv
- feature_importance_{model}.csv
- final_metrics_{model}.csv
"""

from pathlib import Path
import pandas as pd


# --------------------------------------------------
# Dataset Paths
# --------------------------------------------------

DATASET_PATHS = {
    "FD001": Path("results"),
    "FD002": Path("results/fd002"),
    "FD003": Path("results/fd003"),
    "FD004": Path("results/fd004"),
}


# --------------------------------------------------
# Generic Safe Loader
# --------------------------------------------------

def safe_read_csv(filepath):
    """
    Read CSV safely.
    Returns empty DataFrame if file is missing.
    """

    try:
        return pd.read_csv(filepath)

    except Exception as e:

        print(f"Warning: Could not load {filepath}")
        print(e)

        return pd.DataFrame()


# --------------------------------------------------
# Reasoning Results
# --------------------------------------------------

def load_reasoning_results(dataset_name, model_name="lstm"):

    dataset_path = DATASET_PATHS[dataset_name]

    if model_name.lower() == "lstm":
        file_path = dataset_path / "reasoning_results.csv"
    else:
        file_path = dataset_path / f"reasoning_results_{model_name.lower()}.csv"

    # Fallback to standard path if model-specific path doesn't exist
    if not file_path.exists() and model_name.lower() != "lstm":
        file_path = dataset_path / "reasoning_results.csv"

    return safe_read_csv(file_path)


# --------------------------------------------------
# SHAP Feature Importance
# --------------------------------------------------

def load_feature_importance(dataset_name, model_name="lstm"):

    dataset_path = DATASET_PATHS[dataset_name]

    if model_name.lower() == "lstm":
        file_path = dataset_path / "shap" / "feature_importance.csv"
    else:
        file_path = dataset_path / "shap" / f"feature_importance_{model_name.lower()}.csv"

    # Fallback to standard path if model-specific path doesn't exist
    if not file_path.exists() and model_name.lower() != "lstm":
        file_path = dataset_path / "shap" / "feature_importance.csv"

    return safe_read_csv(file_path)


# --------------------------------------------------
# Metrics
# --------------------------------------------------

def load_metrics(dataset_name, model_name="lstm"):

    dataset_path = DATASET_PATHS[dataset_name]

    if model_name.lower() == "lstm":
        file_path = dataset_path / "metrics" / "final_metrics.csv"
    else:
        file_path = dataset_path / "metrics" / f"final_metrics_{model_name.lower()}.csv"

    # Fallback to standard path if model-specific path doesn't exist
    if not file_path.exists() and model_name.lower() != "lstm":
        file_path = dataset_path / "metrics" / "final_metrics.csv"

    return safe_read_csv(file_path)


# --------------------------------------------------
# Load Everything For One Dataset
# --------------------------------------------------

def load_dataset(dataset_name, model_name="lstm"):

    return {
        "reasoning": load_reasoning_results(dataset_name, model_name),
        "feature_importance": load_feature_importance(dataset_name, model_name),
        "metrics": load_metrics(dataset_name, model_name)
    }


# --------------------------------------------------
# Load All Datasets
# --------------------------------------------------

def load_all_reasoning_results(model_name="lstm"):

    all_dfs = []

    for dataset_name in DATASET_PATHS:

        df = load_reasoning_results(dataset_name, model_name)

        if not df.empty:

            df = df.copy()

            df["Dataset"] = dataset_name

            all_dfs.append(df)

    if len(all_dfs) == 0:
        return pd.DataFrame()

    return pd.concat(
        all_dfs,
        ignore_index=True
    )


# --------------------------------------------------
# Dataset Names
# --------------------------------------------------

def get_available_datasets():

    return [
        "All",
        "FD001",
        "FD002",
        "FD003",
        "FD004"
    ]

def get_reasoning_data(dataset_name, model_name="lstm"):
    """
    Returns reasoning dataframe for a specific dataset
    or all datasets combined.
    """

    if dataset_name == "All":
        return load_all_reasoning_results(model_name)

    return load_reasoning_results(dataset_name, model_name)