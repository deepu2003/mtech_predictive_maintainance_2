import numpy as np
import pandas as pd

class EngineDigitalTwin:
    """
    Digital Twin representation of an aircraft turbofan engine.
    Synchronizes physical sensor telemetry with digital states,
    detects anomalies, and verifies thermodynamic boundary limits.
    """
    def __init__(self, engine_id, dataset="FD001"):
        self.engine_id = engine_id
        self.dataset = dataset
        self.cycle_count = 0
        self.sensor_history = []
        self.rul_predictions = []
        
        # Define physical safety bounds for key CMAPSS sensors
        self.safety_thresholds = {
            "T24": (500.0, 650.0),    # Total temperature at LPC outlet (deg R)
            "T30": (1450.0, 1600.0),  # Total temperature at HPC outlet (deg R)
            "T50": (1200.0, 1400.0),  # Total temperature at LPT outlet (deg R)
            "P30": (500.0, 600.0),    # Pressure at HPC outlet (psia)
            "Nf": (2300.0, 2500.0),   # Physical fan speed (rpm)
            "Nc": (8900.0, 9200.0),   # Physical core speed (rpm)
        }

    def synchronize_state(self, cycle_telemetry):
        """
        Ingest new sensor telemetry row, increment twin state, and check physics bounds.
        """
        self.cycle_count += 1
        self.sensor_history.append(cycle_telemetry)
        
        anomaly_flags = {}
        for sensor, value in cycle_telemetry.items():
            if sensor in self.safety_thresholds:
                min_val, max_val = self.safety_thresholds[sensor]
                if value < min_val or value > max_val:
                    anomaly_flags[sensor] = f"Out of Bounds ({value:.2f} vs [{min_val}, {max_val}])"
        
        return {
            "engine_id": self.engine_id,
            "cycle": self.cycle_count,
            "anomalies": anomaly_flags,
            "status": "Healthy" if not anomaly_flags else "Anomaly Detected"
        }

    def register_rul_prediction(self, predicted_rul, uncertainty):
        """
        Record prediction history to monitor RUL trend stability.
        """
        self.rul_predictions.append({
            "cycle": self.cycle_count,
            "predicted_rul": predicted_rul,
            "uncertainty": uncertainty
        })
        
    def get_health_trajectory(self):
        """
        Return the health status timeline.
        """
        return pd.DataFrame(self.rul_predictions)
