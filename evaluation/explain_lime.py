import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Ridge
from tensorflow.keras.models import load_model

from preprocessing.load_data import load_cmapss_data

def run_lime_explain(dataset, model_name, sample_index=0, num_perturbations=1000):
    print(f"\n=========================================")
    print(f"Running LIME Explainer for {model_name.upper()} on {dataset} (Sample: {sample_index})")
    print(f"=========================================")
    
    # Determine results directories
    base_results_dir = f"results/{dataset.lower()}"
    results_dirs = [base_results_dir]
    if dataset.upper() == "FD001":
        results_dirs.append("results")

    for r_dir in results_dirs:
        os.makedirs(f"{r_dir}/lime", exist_ok=True)

    # Load data
    train_path = f"data/raw/{dataset}/train_{dataset}.txt"
    test_path = f"data/raw/{dataset}/test_{dataset}.txt"
    rul_path = f"data/raw/{dataset}/RUL_{dataset}.txt"
    
    train_df, test_df, rul_df = load_cmapss_data(train_path, test_path, rul_path)
    
    feature_cols = [
        col for col in train_df.columns
        if col not in ["engine_id", "cycle"]
    ]
    
    scaler = MinMaxScaler()
    scaler.fit(train_df[feature_cols])
    
    window_size = 30
    X_test = []
    
    engine_ids = test_df["engine_id"].unique()
    for idx, engine_id in enumerate(engine_ids):
        engine_data = test_df[test_df["engine_id"] == engine_id]
        engine_scaled = scaler.transform(engine_data[feature_cols])
        
        last_window = engine_scaled[-window_size:]
        if len(last_window) < window_size:
            continue
            
        X_test.append(last_window)
        
    X_test = np.array(X_test)
    
    # Load model
    model_path = f"saved_models/{dataset}_{model_name}_final.keras"
    if not os.path.exists(model_path):
        model_path = f"saved_models/{dataset}_{model_name}_best.keras"
    if model_name.lower() == "lstm" and not os.path.exists(model_path):
        model_path = f"saved_models/{dataset}_lstm_best.keras"
        if not os.path.exists(model_path):
            model_path = "saved_models/lstm_engine_split_best.keras"
            
    print(f"Loading model: {model_path}")
    model = load_model(model_path)
    
    # Select target sample instance (window shape: 30, 24)
    target_sample = X_test[sample_index]
    target_pred = model.predict(np.expand_dims(target_sample, axis=0), verbose=0).flatten()[0]
    print(f"Target prediction RUL: {target_pred:.4f}")
    
    # LIME Perturbation Logic
    # We perturb the 30x24 window by adding small Gaussian noise to the scaled signals
    # Shape of perturbed array: (num_perturbations, 30, 24)
    noise = np.random.normal(0, 0.05, size=(num_perturbations, 30, 24))
    perturbed_samples = target_sample + noise
    # Clip back to valid scaling bounds [0, 1]
    perturbed_samples = np.clip(perturbed_samples, 0.0, 1.0)
    
    # Run predictions on perturbations
    perturbed_preds = model.predict(perturbed_samples, verbose=0).flatten()
    
    # Calculate weights/similarities (distance-based kernels)
    # Distance is calculated on the flattened representations
    flat_target = target_sample.flatten()
    flat_perturbed = perturbed_samples.reshape(num_perturbations, -1)
    
    distances = np.linalg.norm(flat_perturbed - flat_target, axis=1)
    # RBF Kernel distance mapping to weights
    kernel_width = np.sqrt(30 * len(feature_cols)) * 0.75
    weights = np.exp(- (distances ** 2) / (kernel_width ** 2))
    
    # Fit interpretable surrogate linear model (Ridge regression)
    # The inputs are the mean values of each sensor over the window (shape: 24 features)
    # The targets are the prediction deviations: perturbed_preds - target_pred
    # This allows us to attribute weights back to each individual sensor channel
    surrogate_X = np.mean(perturbed_samples - target_sample, axis=1) # Shape: (num_perturbations, 24)
    surrogate_y = perturbed_preds - target_pred
    
    surrogate = Ridge(alpha=1.0)
    surrogate.fit(surrogate_X, surrogate_y, sample_weight=weights)
    
    # Local importances (coefficients)
    importances = surrogate.coef_
    
    # Normalize contributions to percentages
    abs_importances = np.abs(importances)
    total_abs = np.sum(abs_importances) if np.sum(abs_importances) > 0 else 1.0
    contributions = (abs_importances / total_abs) * 100.0
    
    importance_df = pd.DataFrame({
        "Feature": feature_cols,
        "LIME_Weight": importances,
        "Contribution_Pct": contributions
    }).sort_values(by="Contribution_Pct", ascending=False)
    
    print("\nLIME Local Feature Explanations:")
    print(importance_df.head(10))
    
    # Save CSV and local plot
    for r_dir in results_dirs:
        csv_path = f"{r_dir}/lime/lime_importance_{model_name.lower()}.csv"
        importance_df.to_csv(csv_path, index=False)
        print(f"Saved LIME CSV to: {csv_path}")
        
        # Save LIME Bar Plot
        plt.figure(figsize=(10, 6))
        top_15 = importance_df.head(15)
        # Plot weights with positive/negative color coding
        colors = ["#2E75B6" if w >= 0 else "#C55A11" for w in top_15["LIME_Weight"]]
        plt.barh(top_15["Feature"], top_15["LIME_Weight"], color=colors)
        plt.gca().invert_yaxis()
        plt.title(f"LIME Local Explanation ({model_name.upper()}) - Sample {sample_index}")
        plt.xlabel("Surrogate Ridge Coefficient (Impact on RUL)")
        plt.ylabel("Sensor Feature")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        
        plot_path = f"{r_dir}/lime/lime_bar_{model_name.lower()}.png"
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"Saved LIME Plot to: {plot_path}")

def main():
    parser = argparse.ArgumentParser(description="Run LIME explanations on model.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset, e.g. FD001")
    parser.add_argument("--model", type=str, required=True, help="Model type")
    parser.add_argument("--sample", type=int, default=0, help="Test sample index to explain")
    parser.add_argument("--perturbations", type=int, default=1000, help="Number of perturbations")
    
    args = parser.parse_args()
    run_lime_explain(args.dataset, args.model, args.sample, args.perturbations)

if __name__ == "__main__":
    main()
