import os
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

class EnsemblePredictor:
    """
    Ensemble RUL Predictor combining LSTM, CNN-LSTM, and Hybrid Attention models.
    Supports Weighted Average and Dynamic Weighting based on validation performance.
    """
    def __init__(self, dataset, base_dir="results"):
        self.dataset = dataset
        self.base_dir = base_dir
        self.model_names = ["lstm", "cnn_lstm", "hybrid_attention"]
        self.models = {}
        self.val_maes = {}
        
        # Load model checkpoints
        self._load_checkpoints()
        # Load validation performance metrics to derive dynamic weights
        self._load_validation_metrics()

    def _load_checkpoints(self):
        for name in self.model_names:
            model_path = f"saved_models/{self.dataset}_{name}_final.keras"
            if not os.path.exists(model_path):
                model_path = f"saved_models/{self.dataset}_{name}_best.keras"
            
            # Special fallback for LSTM
            if name == "lstm" and not os.path.exists(model_path):
                model_path = "saved_models/lstm_engine_split_best.keras"
                
            if os.path.exists(model_path):
                print(f"Ensemble loading model: {name} from {model_path}")
                self.models[name] = load_model(model_path)
            else:
                print(f"Warning: Checkpoint not found for {name} at {model_path}")

    def _load_validation_metrics(self):
        # We read the MAE of each model from their final metrics files
        dataset_folder = "results" if self.dataset.upper() == "FD001" else f"results/{self.dataset.lower()}"
        
        for name in self.model_names:
            metric_file = f"{dataset_folder}/metrics/final_metrics_{name}.csv"
            if os.path.exists(metric_file):
                try:
                    df = pd.read_csv(metric_file)
                    # Extract MAE value
                    mae_row = df[df["Metric"] == "MAE"]
                    if not mae_row.empty:
                        self.val_maes[name] = float(mae_row.iloc[0]["Value"])
                        continue
                except Exception as e:
                    print(f"Error reading metrics for {name}: {e}")
            
            # Fallback default MAEs if metrics file is missing
            fallbacks = {"lstm": 12.0, "cnn_lstm": 11.5, "hybrid_attention": 11.0}
            self.val_maes[name] = fallbacks[name]
        
        print(f"Ensemble validation MAEs: {self.val_maes}")

    def get_dynamic_weights(self):
        """Compute weights proportional to inverse validation MAE."""
        inv_maes = {k: 1.0 / v for k, v in self.val_maes.items() if k in self.models}
        sum_inv = sum(inv_maes.values())
        weights = {k: v / sum_inv for k, v in inv_maes.items()}
        return weights

    def predict_ensemble(self, X_test, mode="dynamic", weights=None, mc_runs=100, training=True):
        """
        Generate ensemble predictions and estimate uncertainty using MC Dropout.
        """
        # Determine weighting scheme
        if mode == "weighted" and weights is not None:
            active_weights = {k: weights.get(k, 0.0) for k in self.models.keys()}
            sum_w = sum(active_weights.values())
            active_weights = {k: v / sum_w for k, v in active_weights.items()}
        else: # Default is dynamic
            active_weights = self.get_dynamic_weights()
            
        print(f"Running Ensemble Prediction ({mode} mode) with weights: {active_weights}")

        # Run MC Dropout on all models and aggregate
        # each model returns shape (mc_runs, num_samples)
        all_model_mc_preds = {}
        for name, model in self.models.items():
            model_mc = []
            for _ in range(mc_runs):
                preds = model(X_test, training=training).numpy().flatten()
                model_mc.append(preds)
            all_model_mc_preds[name] = np.array(model_mc) # Shape: (mc_runs, num_samples)

        # Combine predictions using weights
        num_samples = X_test.shape[0]
        ensemble_mc_preds = np.zeros((mc_runs, num_samples))
        for name, weight in active_weights.items():
            ensemble_mc_preds += weight * all_model_mc_preds[name]

        # Calculate mean prediction and uncertainty (standard deviation)
        mean_predictions = np.mean(ensemble_mc_preds, axis=0)
        std_predictions = np.std(ensemble_mc_preds, axis=0)

        return mean_predictions, std_predictions, active_weights, ensemble_mc_preds

if __name__ == "__main__":
    # Test stub
    pass
