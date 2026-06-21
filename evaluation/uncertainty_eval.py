import os
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import load_model

from preprocessing.load_data import load_cmapss_data

def run_uncertainty_eval(dataset, model_name, mc_runs=100):
    print(f"\n=========================================")
    print(f"Running Uncertainty Eval for {model_name.upper()} on {dataset}")
    print(f"=========================================")

    # Determine results directories
    # To be safe and compatible with dashboard, if FD001, we save to results/ and results/fd001/
    base_results_dir = f"results/{dataset.lower()}"
    results_dirs = [base_results_dir]
    if dataset.upper() == "FD001":
        results_dirs.append("results")

    for r_dir in results_dirs:
        os.makedirs(f"{r_dir}/metrics", exist_ok=True)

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
    
    # Fit MinMaxScaler on train data
    scaler = MinMaxScaler()
    scaler.fit(train_df[feature_cols])
    
    window_size = 30
    X_test = []
    y_test = []
    
    engine_ids = test_df["engine_id"].unique()
    for idx, engine_id in enumerate(engine_ids):
        engine_data = test_df[test_df["engine_id"] == engine_id]
        engine_scaled = scaler.transform(engine_data[feature_cols])
        
        # Use LAST window only
        last_window = engine_scaled[-window_size:]
        if len(last_window) < window_size:
            continue
            
        X_test.append(last_window)
        y_test.append(rul_df.iloc[idx, 0])
        
    X_test = np.array(X_test)
    y_test = np.array(y_test)
    
    print(f"X_test shape: {X_test.shape}")
    print(f"y_test shape: {y_test.shape}")
    
    # Load model / ensemble
    if model_name.lower() == "ensemble":
        from framework.ensemble import EnsemblePredictor
        ensemble_pred = EnsemblePredictor(dataset)
        print("Ensemble predictor loaded for uncertainty evaluation.")
        
        # Deterministic Evaluation (mc_runs=1, training=False)
        det_pred, _, _, _ = ensemble_pred.predict_ensemble(X_test, mode="dynamic", mc_runs=1, training=False)
        det_mae = mean_absolute_error(y_test, det_pred)
        det_rmse = np.sqrt(mean_squared_error(y_test, det_pred))
        print(f"Deterministic Metrics -> MAE: {det_mae:.4f}, RMSE: {det_rmse:.4f}")
        
        # Monte Carlo Dropout
        print(f"Running {mc_runs} Monte Carlo Dropout forward passes on Ensemble...")
        mean_predictions, std_predictions, active_weights, predictions = ensemble_pred.predict_ensemble(
            X_test, mode="dynamic", mc_runs=mc_runs, training=True
        )
    else:
        model_path = f"saved_models/{dataset}_{model_name}_final.keras"
        if not os.path.exists(model_path):
            model_path = f"saved_models/{dataset}_{model_name}_best.keras"
        
        # Special fallback for lstm_engine_split
        if model_name.lower() == "lstm" and not os.path.exists(model_path):
            model_path = f"saved_models/{dataset}_lstm_best.keras"
            if not os.path.exists(model_path):
                model_path = "saved_models/lstm_engine_split_best.keras"
                
        print(f"Loading model from: {model_path}")
        
        custom_objects = {}
        # Import custom layers to register them
        try:
            from models.transformer_encoder import PositionalEmbedding
            custom_objects['PositionalEmbedding'] = PositionalEmbedding
        except ImportError:
            pass
        try:
            from models.tft_model import GatedLinearUnit, GatedResidualNetwork
            custom_objects['GatedLinearUnit'] = GatedLinearUnit
            custom_objects['GatedResidualNetwork'] = GatedResidualNetwork
        except ImportError:
            pass
        try:
            from models.informer_model import DistillingLayer
            custom_objects['DistillingLayer'] = DistillingLayer
        except ImportError:
            pass
            
        model = load_model(model_path, custom_objects=custom_objects, compile=False)
        
        # Deterministic Evaluation
        det_pred = model.predict(X_test, verbose=0).flatten()
        det_mae = mean_absolute_error(y_test, det_pred)
        det_rmse = np.sqrt(mean_squared_error(y_test, det_pred))
        print(f"Deterministic Metrics -> MAE: {det_mae:.4f}, RMSE: {det_rmse:.4f}")
        
        # Monte Carlo Dropout
        print(f"Running {mc_runs} Monte Carlo Dropout forward passes...")
        predictions = []
        for i in range(mc_runs):
            preds = model(X_test, training=True).numpy()
            predictions.append(preds.flatten())
            
        predictions = np.array(predictions)
        mean_predictions = np.mean(predictions, axis=0)
        std_predictions = np.std(predictions, axis=0)
    
    # Metrics based on MC mean
    mae = mean_absolute_error(y_test, mean_predictions)
    rmse = np.sqrt(mean_squared_error(y_test, mean_predictions))
    avg_uncertainty = np.mean(std_predictions)
    
    print(f"MC Dropout Metrics -> MAE: {mae:.4f}, RMSE: {rmse:.4f}, Avg Uncertainty: {avg_uncertainty:.4f}")
    
    # Calculate 95% Confidence Bounds
    lower_bound = np.percentile(predictions, 2.5, axis=0)
    upper_bound = np.percentile(predictions, 97.5, axis=0)
    pi_width = upper_bound - lower_bound
    covered = (y_test >= lower_bound) & (y_test <= upper_bound)
    picp = np.mean(covered)
    avg_pi_width = np.mean(pi_width)
    
    print(f"Reliability -> PICP (95% CI Coverage): {picp*100:.2f}%, Avg PI Width: {avg_pi_width:.2f}")
    
    results_df = pd.DataFrame({
        "True_RUL": y_test,
        "Predicted_RUL": mean_predictions,
        "Uncertainty": std_predictions,
        "Lower_Bound": lower_bound,
        "Upper_Bound": upper_bound,
        "Interval_Width": pi_width,
        "Covered": covered.astype(int)
    })
    
    results_df["Absolute_Error"] = (results_df["True_RUL"] - results_df["Predicted_RUL"]).abs()
    
    # Correlation between Uncertainty and Error
    correlation = results_df["Uncertainty"].corr(results_df["Absolute_Error"])
    if np.isnan(correlation):
        correlation = 0.0
    print(f"Correlation (Uncertainty vs Error): {correlation:.4f}")
    
    # Composite Risk Score calculation
    max_rul = np.max(mean_predictions) if np.max(mean_predictions) > 0 else 1.0
    failure_proximity = 1 - (mean_predictions / max_rul)
    
    max_std = np.max(std_predictions) if np.max(std_predictions) > 0 else 1.0
    uncertainty_score = std_predictions / max_std
    
    risk_score_raw = failure_proximity * (1 + uncertainty_score)
    max_risk_raw = np.max(risk_score_raw) if np.max(risk_score_raw) > 0 else 1.0
    risk_score = risk_score_raw / max_risk_raw
    results_df["Risk_Score"] = risk_score
    
    # Risk Categories (based on percentiles)
    q25 = np.percentile(risk_score, 25)
    q75 = np.percentile(risk_score, 75)
    
    def risk_category(score):
        if score < q25:
            return "Low"
        elif score < q75:
            return "Medium"
        else:
            return "High"
            
    results_df["Risk_Category"] = results_df["Risk_Score"].apply(risk_category)
    
    # Recommendations
    def maintenance_action(category):
        if category == "Low":
            return "Continue normal operation"
        elif category == "Medium":
            return "Schedule preventive inspection"
        else:
            return "Immediate maintenance attention recommended"
            
    results_df["Recommendation"] = results_df["Risk_Category"].apply(maintenance_action)
    
    # Risk Validation
    corr_risk_rul, _ = spearmanr(risk_score, y_test)
    corr_risk_error, _ = spearmanr(risk_score, results_df["Absolute_Error"])
    if np.isnan(corr_risk_rul): corr_risk_rul = 0.0
    if np.isnan(corr_risk_error): corr_risk_error = 0.0
    
    print(f"Risk Validation -> Risk vs RUL: {corr_risk_rul:.4f}, Risk vs Error: {corr_risk_error:.4f}")
    
    # Save Metrics
    metrics_df = pd.DataFrame({
        "Metric": [
            "MAE",
            "RMSE",
            "Avg_Uncertainty",
            "Uncertainty_Error_Correlation",
            "Risk_RUL_Correlation",
            "Risk_Error_Correlation",
            "PICP",
            "Avg_PI_Width"
        ],
        "Value": [
            mae,
            rmse,
            avg_uncertainty,
            correlation,
            corr_risk_rul,
            corr_risk_error,
            picp,
            avg_pi_width
        ]
    })
    
    for r_dir in results_dirs:
        # If model is lstm, save as standard names as well
        if model_name.lower() == "lstm":
            metrics_df.to_csv(f"{r_dir}/metrics/final_metrics.csv", index=False)
            results_df.to_csv(f"{r_dir}/uncertainty_results.csv", index=False)
            
        metrics_df.to_csv(f"{r_dir}/metrics/final_metrics_{model_name.lower()}.csv", index=False)
        results_df.to_csv(f"{r_dir}/uncertainty_results_{model_name.lower()}.csv", index=False)
        print(f"Saved uncertainty and metric results to: {r_dir}")

def main():
    parser = argparse.ArgumentParser(description="Run uncertainty and risk evaluation on trained model.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset code, e.g. FD001")
    parser.add_argument("--model", type=str, required=True, help="Model: lstm, gru, bilstm, cnn_lstm, hybrid_attention")
    parser.add_argument("--mc_runs", type=int, default=100, help="Number of MC Dropout runs")
    
    args = parser.parse_args()
    run_uncertainty_eval(args.dataset, args.model, args.mc_runs)

if __name__ == "__main__":
    main()
