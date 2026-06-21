import numpy as np

class PhysicsGuidedKnowledgeEngine:
    """
    Combines domain physics and operational limits (rules)
    with the Deep Learning predictions to adjust RUL forecasts.
    """
    def __init__(self):
        # Operational limits based on engine thermodynamics
        self.egt_limit = 1350.0  # Exhaust Gas Temperature limit (deg R) (T50)
        self.hpc_p_limit = 580.0  # High-pressure compressor outlet pressure limit (psia) (P30)

    def apply_physics_rules(self, predicted_rul, sensor_values):
        """
        Evaluate physical constraints and adjust RUL if severe degradation is physically evident.
        """
        adjusted_rul = predicted_rul
        rules_triggered = []
        
        # Rule 1: Exhaust Gas Temperature (T50) degradation check
        # EGT increases as engine degrades due to turbine blade wear
        t50_val = sensor_values.get("T50", 0.0)
        if t50_val > self.egt_limit:
            egt_margin = t50_val - self.egt_limit
            # Force RUL down if temperature is extremely high
            adjustment = min(20, int(egt_margin * 0.5))
            adjusted_rul = max(1, adjusted_rul - adjustment)
            rules_triggered.append(f"EGT Exceedance (T50={t50_val:.1f}): RUL decreased by {adjustment} cycles")
            
        # Rule 2: Compressor Discharge Pressure (P30) surge risk
        # P30 decreases when compressor efficiency degrades
        p30_val = sensor_values.get("P30", 0.0)
        if p30_val > 0 and p30_val < 480.0:
            pressure_deficit = 480.0 - p30_val
            adjustment = min(15, int(pressure_deficit * 0.2))
            adjusted_rul = max(1, adjusted_rul - adjustment)
            rules_triggered.append(f"Compressor Discharge Pressure Deficit (P30={p30_val:.1f}): RUL decreased by {adjustment} cycles")
            
        return {
            "original_rul": predicted_rul,
            "adjusted_rul": adjusted_rul,
            "rules_triggered": rules_triggered,
            "override_active": len(rules_triggered) > 0
        }
