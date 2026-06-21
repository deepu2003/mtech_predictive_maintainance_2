# FROZEN EXPERIMENTAL RECORD

Dataset: <DATASET_NAME>

## Official Model

<Model_File>

---

## Official Deterministic Metrics

These are the authoritative model-comparison metrics and must be used for:

* Thesis reporting
* Results tables
* Journal reporting
* Model comparison

MAE = <MAE>

RMSE = <RMSE>

---

## Benchmark Comparison

### Baseline LSTM

MAE = <BASELINE_MAE>

RMSE = <BASELINE_RMSE>

### CNN+Transformer

MAE = <CNN_MAE>

RMSE = <CNN_RMSE>

---

## Uncertainty Metrics

Avg_Uncertainty = <AVG_UNCERTAINTY>

Uncertainty_Error_Correlation = <UNCERTAINTY_ERROR_CORRELATION>

---

## Risk Metrics

Risk_RUL_Correlation = <RISK_RUL_CORRELATION>

Risk_Error_Correlation = <RISK_ERROR_CORRELATION>

---

## Risk Framework

Risk Score Components:

* Failure Proximity
* Predictive Uncertainty

Composite Risk:

Risk = Failure_Proximity × (1 + Uncertainty)

Risk Categories:

### Low

Continue normal operation

### Medium

Schedule preventive inspection

### High

Immediate maintenance attention recommended

---

## Methodology Validation

Completed:

* Engine-level train/validation split
* Leakage prevention verification
* LSTM predictor
* CNN+Transformer comparison
* SHAP explainability
* Monte Carlo uncertainty estimation
* Composite risk scoring
* Maintenance recommendation framework
* Reviewer-defensibility audit

---

## Notes

Monte Carlo Dropout metrics may vary slightly between executions because dropout sampling is stochastic.

Deterministic predictor metrics remain the official model-comparison metrics.

---

## Freeze Status

STATUS: FROZEN

Do not modify reported deterministic metrics after this point.
