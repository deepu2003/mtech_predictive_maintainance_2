import os
import argparse
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import load_model

from preprocessing.load_data import load_cmapss_data
from framework.physics_postprocess import enforce_monotonic_wear, enforce_strict_monotonic_wear

def evaluate_models_comparison(dataset):
    print(f"\n=========================================")
    print(f"Comparing All Models on Dataset {dataset}")
    print(f"=========================================")

    # Load data
    train_path = f"data/raw/{dataset}/train_{dataset}.txt"
    test_path = f"data/raw/{dataset}/test_{dataset}.txt"
    rul_path = f"data/raw/{dataset}/RUL_{dataset}.txt"
    
    train_df, test_df, rul_df = load_cmapss_data(train_path, test_path, rul_path)
    
    # Feature columns
    feature_cols = [
        col for col in train_df.columns
        if col not in ["engine_id", "cycle"]
    ]
    
    # MinMaxScaler fit on train data
    scaler = MinMaxScaler()
    scaler.fit(train_df[feature_cols])
    
    window_size = 30
    engine_ids = test_df["engine_id"].unique()
    
    # 1. Prepare test windows for full sequential prediction (to allow physics calibration)
    X_test_all = []
    y_test_last = []
    engine_ids_all = []
    last_window_indices = []
    
    current_idx = 0
    for idx, engine_id in enumerate(engine_ids):
        engine_data = test_df[test_df["engine_id"] == engine_id]
        engine_scaled = scaler.transform(engine_data[feature_cols])
        
        # We need at least window_size readings to predict
        if len(engine_scaled) < window_size:
            continue
            
        # Generate all sequences for this engine
        for i in range(len(engine_scaled) - window_size + 1):
            X_test_all.append(engine_scaled[i:i + window_size])
            engine_ids_all.append(engine_id)
            
        # The last window index for this engine
        last_window_indices.append(current_idx + len(engine_scaled) - window_size)
        current_idx += (len(engine_scaled) - window_size + 1)
        
        # Ground truth RUL for the last step of this engine
        y_test_last.append(rul_df.iloc[idx, 0])
        
    X_test_all = np.array(X_test_all)
    y_test_last = np.array(y_test_last)
    engine_ids_all = np.array(engine_ids_all)
    
    print(f"Total engines evaluated: {len(y_test_last)}")
    print(f"Total window sequences generated: {X_test_all.shape[0]}")
    
    models_to_compare = ["lstm", "gru", "bilstm", "cnn_lstm", "hybrid_attention", "cnn_transformer"]
    results = []
    
    for model_name in models_to_compare:
        model_path = f"saved_models/{dataset}_{model_name}_best.keras"
        if not os.path.exists(model_path):
            print(f"Model checkpoint not found for {model_name} at: {model_path}. Skipping.")
            continue
            
        print(f"\nEvaluating model: {model_name.upper()}")
        model = load_model(model_path)
        
        # Predict all sequences
        start_time = time.time()
        y_pred_all = model.predict(X_test_all, verbose=0).flatten()
        inference_time = (time.time() - start_time) * 1000 / len(y_test_last) # ms per engine
        
        # Parameter count
        param_count = model.count_params()
        
        # Uncalibrated predictions (just the last step predictions)
        y_pred_uncal = y_pred_all[last_window_indices]
        
        # Calculate raw error metrics
        mae_raw = mean_absolute_error(y_test_last, y_pred_uncal)
        rmse_raw = np.sqrt(mean_squared_error(y_test_last, y_pred_uncal))
        
        # Apply physics calibration (Monotonic non-increasing)
        y_pred_calibrated_all = enforce_monotonic_wear(y_pred_all, engine_ids_all)
        y_pred_cal = y_pred_calibrated_all[last_window_indices]
        mae_cal = mean_absolute_error(y_test_last, y_pred_cal)
        rmse_cal = np.sqrt(mean_squared_error(y_test_last, y_pred_cal))
        
        # Apply strict physics calibration (Strict monotonic wear decrease)
        y_pred_strict_all = enforce_strict_monotonic_wear(y_pred_all, engine_ids_all)
        y_pred_strict = y_pred_strict_all[last_window_indices]
        mae_strict = mean_absolute_error(y_test_last, y_pred_strict)
        rmse_strict = np.sqrt(mean_squared_error(y_test_last, y_pred_strict))
        
        results.append({
            "Model": model_name.upper(),
            "Params": param_count,
            "Inference Time (ms/engine)": inference_time,
            "Raw MAE": mae_raw,
            "Raw RMSE": rmse_raw,
            "Physics MAE (Monotonic)": mae_cal,
            "Physics RMSE (Monotonic)": rmse_cal,
            "Physics MAE (Strict)": mae_strict,
            "Physics RMSE (Strict)": rmse_strict
        })
        
        print(f"Raw -> MAE: {mae_raw:.4f}, RMSE: {rmse_raw:.4f}")
        print(f"Monotonic -> MAE: {mae_cal:.4f}, RMSE: {rmse_cal:.4f}")
        print(f"Strict Monotonic -> MAE: {mae_strict:.4f}, RMSE: {rmse_strict:.4f}")
        
    if not results:
        print("No models were evaluated.")
        return
        
    df_results = pd.DataFrame(results)
    
    # Save results to markdown
    os.makedirs(f"results/{dataset}", exist_ok=True)
    md_path = f"results/{dataset}/model_comparison_v2.md"
    
    with open(md_path, "w") as f:
        f.write(f"# Model Comparison and Physics Calibration Results - Dataset {dataset}\n\n")
        f.write("This report provides a comparative analysis of the baseline and newly implemented models, ")
        f.write("and highlights the performance impact of enforcing physics-informed wear monotonicity constraints.\n\n")
        
        f.write("## Model Performance Table\n\n")
        f.write(df_results.to_markdown(index=False))
        f.write("\n\n")
        
        f.write("## Key Findings\n\n")
        f.write("### 1. Model Complexity vs. Performance\n")
        f.write("- **GRU** provides a fast, lightweight alternative (fewer parameters) suitable for **Edge AI** applications.\n")
        f.write("- **CNN-LSTM-GRU with Attention** represents the state-of-the-art hybrid model that combines spatial conv features, bidirectional sequential processing, and attention weighting.\n\n")
        
        f.write("### 2. Physics-Informed Post-Processing Impact\n")
        f.write("- Applying the **Monotonic Wear Constraint** (which enforces that predicted RUL cannot increase as cycles advance) filters out noisy fluctuations.\n")
        f.write("- Applying the **Strict Monotonic Wear Constraint** (which enforces that predicted RUL must decrease by at least 1 per cycle) represents the physical degradation pattern of irreversible turbine wear.\n")
        
    print(f"\nSaved comparison results to: {md_path}")
    print(df_results.to_string(index=False))

def main():
    parser = argparse.ArgumentParser(description="Evaluate and compare all trained models on test set.")
    parser.add_argument("dataset", type=str, help="Dataset code, e.g. FD001, FD002, FD003, FD004")
    args = parser.parse_args()
    evaluate_models_comparison(args.dataset)

if __name__ == "__main__":
    main()
