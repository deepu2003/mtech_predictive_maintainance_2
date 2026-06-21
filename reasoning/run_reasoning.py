"""
Run Reasoning Layer

Processes:
- FD001 (results)
- FD002
- FD003
- FD004

Input:
    uncertainty_results_{model}.csv

Output:
    reasoning_results_{model}.csv

Adds:
    - Decision_Confidence
    - Reasoning_Priority
    - Reasoning_Trace
    - Decision_Rationale
    - Confidence Threshold Metadata
"""

import os
import argparse
import pandas as pd

from reasoning.reasoning_engine import (
    get_decision_confidence,
    get_priority,
    generate_reasoning_trace,
    generate_decision_rationale,
    get_maintenance_action
)

DATASETS = [
    "results",
    "results/fd002",
    "results/fd003",
    "results/fd004"
]

MODELS = [
    "lstm",
    "gru",
    "bilstm",
    "cnn_lstm",
    "hybrid_attention",
    "cnn_transformer",
    "transformer",
    "tft",
    "informer",
    "ensemble"
]


def process_dataset(dataset_path, model_name):
    if model_name == "lstm":
        input_file = os.path.join(
            dataset_path,
            "uncertainty_results.csv"
        )
    else:
        input_file = os.path.join(
            dataset_path,
            f"uncertainty_results_{model_name}.csv"
        )

    if not os.path.exists(input_file):
        print(f"Skipping: {input_file} not found")
        return

    print(f"\nProcessing: {dataset_path} for model {model_name.upper()}")

    df = pd.read_csv(input_file)

    # ------------------------------------------
    # Percentile-based confidence thresholds
    # ------------------------------------------

    low_threshold = df["Uncertainty"].quantile(0.33)
    high_threshold = df["Uncertainty"].quantile(0.66)

    print(
        f"Confidence Thresholds -> "
        f"P33={low_threshold:.4f}, "
        f"P66={high_threshold:.4f}"
    )

    decision_confidence = []
    reasoning_priority = []
    reasoning_trace = []
    decision_rationale = []
    maintenance_action_rec = []

    # ------------------------------------------
    # Process each row
    # ------------------------------------------

    for _, row in df.iterrows():

        confidence = get_decision_confidence(
            row["Uncertainty"],
            low_threshold,
            high_threshold
        )

        priority = get_priority(
            row["Predicted_RUL"],
            row["Risk_Category"],
            confidence
        )

        trace = generate_reasoning_trace(
            predicted_rul=row["Predicted_RUL"],
            uncertainty=row["Uncertainty"],
            risk_category=row["Risk_Category"],
            priority=priority,
            low_threshold=low_threshold,
            high_threshold=high_threshold
        )

        rationale = generate_decision_rationale(
            row["Risk_Category"],
            confidence,
            priority
        )

        action = get_maintenance_action(priority)
        decision_confidence.append(confidence)
        reasoning_priority.append(priority)
        reasoning_trace.append(trace)
        decision_rationale.append(rationale)
        maintenance_action_rec.append(action)

    # ------------------------------------------
    # Add new columns
    # ------------------------------------------

    df["Decision_Confidence"] = decision_confidence
    df["Reasoning_Priority"] = reasoning_priority
    df["Reasoning_Trace"] = reasoning_trace
    df["Decision_Rationale"] = decision_rationale
    df["Maintenance_Action"] = maintenance_action_rec

    df["Confidence_Low_Threshold"] = low_threshold
    df["Confidence_High_Threshold"] = high_threshold

    # ------------------------------------------
    # Save results
    # ------------------------------------------
    
    # Save as model-specific
    output_file_model = os.path.join(
        dataset_path,
        f"reasoning_results_{model_name}.csv"
    )
    df.to_csv(output_file_model, index=False)
    print(f"Saved: {output_file_model}")

    # For lstm, also save to standard reasoning_results.csv
    if model_name == "lstm":
        output_file_std = os.path.join(
            dataset_path,
            "reasoning_results.csv"
        )
        df.to_csv(output_file_std, index=False)
        print(f"Saved: {output_file_std}")

    print("\nPriority Distribution")
    print(
        df["Reasoning_Priority"]
        .value_counts()
        .sort_index()
    )

    print("\nConfidence Distribution")
    print(
        df["Decision_Confidence"]
        .value_counts()
        .sort_index()
    )


def main():
    parser = argparse.ArgumentParser(description="Run reasoning layer on uncertainty results.")
    parser.add_argument("--model", type=str, default="all", help="Model name or 'all'")
    args = parser.parse_args()

    print("\n========== REASONING LAYER ==========")

    models_to_run = MODELS if args.model.lower() == "all" else [args.model.lower()]

    for dataset_path in DATASETS:
        for model in models_to_run:
            process_dataset(dataset_path, model)

    print("\nReasoning generation complete.")


if __name__ == "__main__":
    main()