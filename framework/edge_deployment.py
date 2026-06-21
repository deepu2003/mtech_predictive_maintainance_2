import numpy as np

class EdgeDeploymentEstimator:
    """
    Evaluates deep learning models for Edge AI deployment.
    Calculates floating point operations, model size, and estimates 
    FP32 vs INT8/FP16 quantization footprint and speedups.
    """
    def __init__(self, model_name, parameter_count):
        self.model_name = model_name
        self.parameter_count = parameter_count

    def estimate_footprint(self):
        """
        Estimate memory usage for different precisions.
        """
        # 1 parameter = 4 bytes in Float32
        fp32_size_mb = (self.parameter_count * 4) / (1024 * 1024)
        fp16_size_mb = fp32_size_mb / 2
        int8_size_mb = fp32_size_mb / 4
        
        return {
            "FP32_Size_MB": fp32_size_mb,
            "FP16_Size_MB": fp16_size_mb,
            "INT8_Size_MB": int8_size_mb
        }

    def estimate_latency(self, target_hardware="ARM_Cortex_M7"):
        """
        Estimate model execution time in milliseconds depending on hardware category.
        """
        # Base multiplier based on parameters
        base_ops = self.parameter_count * 2 # Multiply-accumulates
        
        hardware_coeffs = {
            "ARM_Cortex_M7": 2.0e-7,   # slow CPU
            "Raspberry_Pi_4": 1.5e-8,  # Edge CPU
            "Jetson_Nano": 1.0e-9,     # Edge GPU
            "STM32_MCU": 5.0e-7        # Ultra-low-power MCU
        }
        
        coeff = hardware_coeffs.get(target_hardware, 1.5e-8)
        base_latency_ms = base_ops * coeff
        
        # Quantization speedups: FP16 (1.5x speedup), INT8 (3.0x speedup)
        return {
            "Hardware": target_hardware,
            "FP32_Latency_MS": base_latency_ms,
            "FP16_Latency_MS": base_latency_ms / 1.5,
            "INT8_Latency_MS": base_latency_ms / 3.0
        }

    def get_deployment_score(self):
        """
        Calculates an edge readiness index (0 to 100) based on complexity.
        """
        fp32_size = self.estimate_footprint()["FP32_Size_MB"]
        if fp32_size < 1.0:
            score = 95
        elif fp32_size < 5.0:
            score = 80
        elif fp32_size < 20.0:
            score = 65
        else:
            score = 40
            
        return {
            "Model": self.model_name,
            "Parameters": self.parameter_count,
            "FP32_Size_MB": fp32_size,
            "Edge_Readiness_Score": score,
            "Recommendation": "Highly Suitable" if score >= 80 else "Suitable with Quantization" if score >= 60 else "Not Recommended for Edge"
        }
