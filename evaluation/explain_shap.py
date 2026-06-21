import os
import argparse
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

from preprocessing.load_data import load_cmapss_data

def run_explain_shap(dataset, model_name):
    print(f"\n=========================================")
    print(f"Running SHAP Explainer for {model_name.upper()} on {dataset}")
    print(f"=========================================")

    # Determine results directories (to support both standard results/ and results/fd001/)
    base_results_dir = f"results/{dataset.lower()}"
    results_dirs = [base_results_dir]
    if dataset.upper() == "FD001":
        results_dirs.append("results")

    for r_dir in results_dirs:
        os.makedirs(f"{r_dir}/shap", exist_ok=True)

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
    print(f"X_test shape: {X_test.shape}")
    
    # Load model
    if model_name.lower() == "ensemble":
        from framework.ensemble import EnsemblePredictor
        ensemble_pred = EnsemblePredictor(dataset)
        print("Ensemble predictor created for SHAP evaluation.")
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
    
    # SHAP background and explain samples
    # We restrict background and explain size to ensure reasonable runtime on CPU
    background = X_test[:10]
    explain_data = X_test[:10]
    
    print(f"Background shape: {background.shape}")
    print(f"Explain data shape: {explain_data.shape}")
    
    # SHAP Explainer with robust fallback
    try:
        if model_name.lower() == "ensemble":
            background_flat = background.reshape(background.shape[0], -1)
            explain_data_flat = explain_data.reshape(explain_data.shape[0], -1)
            
            def flat_predict(x_flat):
                x_3d = x_flat.reshape(-1, window_size, len(feature_cols))
                mean_preds, _, _, _ = ensemble_pred.predict_ensemble(x_3d, mode="dynamic", mc_runs=5, training=False)
                return mean_preds
                
            print("KernelExplainer created for Ensemble, computing SHAP values...")
            explainer = shap.KernelExplainer(flat_predict, background_flat)
            shap_values_flat = explainer.shap_values(explain_data_flat)
            if isinstance(shap_values_flat, list):
                shap_values_flat = shap_values_flat[0]
            shap_values = shap_values_flat.reshape(explain_data.shape[0], window_size, len(feature_cols))
        else:
            explainer = shap.GradientExplainer(model, background)
            print("GradientExplainer created, computing SHAP values...")
            shap_values = explainer.shap_values(explain_data)
    except Exception as e:
        print(f"GradientExplainer failed with: {e}. Falling back to KernelExplainer...")
        background_flat = background.reshape(background.shape[0], -1)
        explain_data_flat = explain_data.reshape(explain_data.shape[0], -1)
        
        def flat_predict(x_flat):
            x_3d = x_flat.reshape(-1, window_size, len(feature_cols))
            return model.predict(x_3d, verbose=0).flatten()
            
        explainer = shap.KernelExplainer(flat_predict, background_flat)
        shap_values_flat = explainer.shap_values(explain_data_flat)
        if isinstance(shap_values_flat, list):
            shap_values_flat = shap_values_flat[0]
        shap_values = shap_values_flat.reshape(explain_data.shape[0], window_size, len(feature_cols))
        
    print("SHAP calculation complete")
    
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
        
    print(f"Raw SHAP shape: {shap_values.shape}")
    
    # Squeeze if there's an extra output dimension
    if len(shap_values.shape) == 4 and shap_values.shape[-1] == 1:
        shap_values = np.squeeze(shap_values, axis=-1)
    elif len(shap_values.shape) == 3:
        pass # already squeezed or correct shape
    else:
        shap_values = np.squeeze(shap_values)
        
    print(f"SHAP shape after squeeze: {shap_values.shape}")
    
    # Compute mean absolute importance over sample and time dimensions
    # shap_values shape: (num_samples, window_size, num_features)
    feature_importance = np.mean(np.abs(shap_values), axis=(0, 1))
    
    importance_df = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": feature_importance
    }).sort_values(by="Importance", ascending=False)
    
    print("\nTop Features:")
    print(importance_df.head(10))
    
    # Save files to all target directories
    for r_dir in results_dirs:
        # Standard filenames for lstm
        if model_name.lower() == "lstm":
            importance_df.to_csv(f"{r_dir}/shap/feature_importance.csv", index=False)
            
        csv_path = f"{r_dir}/shap/feature_importance_{model_name.lower()}.csv"
        importance_df.to_csv(csv_path, index=False)
        print(f"Saved SHAP CSV to: {csv_path}")
        
        # Generate summary and bar plots
        # Summary Plot
        plt.figure()
        shap_summary = np.mean(shap_values, axis=1)
        feature_summary = np.mean(explain_data, axis=1)
        shap.summary_plot(
            shap_summary,
            feature_summary,
            feature_names=feature_cols,
            show=False
        )
        plt.tight_layout()
        summary_plot_path = f"{r_dir}/shap/shap_summary_{model_name.lower()}.png"
        if model_name.lower() == "lstm":
            plt.savefig(f"{r_dir}/shap/shap_summary.png", dpi=300, bbox_inches="tight")
        plt.savefig(summary_plot_path, dpi=300, bbox_inches="tight")
        plt.close()
        
        # Bar Plot
        plt.figure(figsize=(10, 6))
        plt.barh(importance_df["Feature"], importance_df["Importance"])
        plt.gca().invert_yaxis()
        plt.title(f"SHAP Feature Importance ({model_name.upper()})")
        plt.tight_layout()
        bar_plot_path = f"{r_dir}/shap/shap_bar_{model_name.lower()}.png"
        if model_name.lower() == "lstm":
            plt.savefig(f"{r_dir}/shap/shap_bar.png", dpi=300)
        plt.savefig(bar_plot_path, dpi=300)
        plt.close()
        
        print(f"Saved SHAP figures to: {r_dir}/shap/")

def main():
    parser = argparse.ArgumentParser(description="Run SHAP explanation on trained model.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset code, e.g. FD001")
    parser.add_argument("--model", type=str, required=True, help="Model: lstm, gru, bilstm, cnn_lstm, hybrid_attention")
    
    args = parser.parse_args()
    run_explain_shap(args.dataset, args.model)

if __name__ == "__main__":
    main()
