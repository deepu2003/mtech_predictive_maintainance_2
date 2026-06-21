# M.Tech Predictive Maintenance Project Status

## Project Overview

Title:
Predictive Maintenance using Deep Learning, Explainability, Uncertainty Estimation, Risk Scoring, and Maintenance Recommendation Frameworks

Dataset:
NASA CMAPSS

Datasets Evaluated:

* FD001
* FD002
* FD003
* FD004

---

# Experimental Phase Status

STATUS: COMPLETED AND FROZEN

Frozen Experimental Scripts:

* models/train_lstm_engine_split.py
* evaluation/evaluate_lstm.py
* evaluation/uncertainty_lstm.py
* evaluation/explain_lstm_shap.py

No further modifications should be made to these scripts without creating a separate experimental branch.

---

# Official Deterministic Results

| Dataset | MAE     | RMSE    |
| ------- | ------- | ------- |
| FD001   | 11.2679 | 15.3502 |
| FD002   | 23.0782 | 32.4892 |
| FD003   | 12.2926 | 16.5193 |
| FD004   | 27.0456 | 35.3813 |

---

# Key Cross-Dataset Finding

Operating-condition variability has a substantially larger impact on RUL prediction difficulty than the introduction of an additional fault mode.

Evidence:

FD001 (1 Operating Condition, 1 Fault Mode)
→ MAE = 11.2679

FD002 (6 Operating Conditions, 1 Fault Mode)
→ MAE = 23.0782

FD003 (1 Operating Condition, 2 Fault Modes)
→ MAE = 12.2926

FD004 (6 Operating Conditions, 2 Fault Modes)
→ MAE = 27.0456

Observation:

Increasing operating-condition complexity produces a significantly larger degradation in prediction performance than introducing an additional fault mode.

---

# Completed Components

## Prediction Framework

* LSTM Predictor
* Engine-Level Train/Validation Split
* Leakage Prevention Validation
* Deterministic Evaluation

## Comparative Evaluation

* CNN+Transformer Baseline Comparison
* Cross-Dataset Analysis

## Explainability

* SHAP Explainability
* Global Feature Importance
* SHAP Visualizations

## Uncertainty Estimation

* Monte Carlo Dropout
* Confidence Awareness
* Error-Uncertainty Correlation Analysis

## Risk Framework

* Composite Risk Scoring
* Risk Categorization
* Risk-RUL Correlation Analysis

## Recommendation Framework

* Rule-Based Maintenance Recommendations
* Risk-Aware Decision Support

---

# Framework Layer Status

STATUS: COMPLETED

Framework Components:

* predictor.py
* frozen_results.py
* metrics.py
* uncertainty.py
* explainability.py
* risk.py
* recommendation.py

Entry Point:

run_pipeline.py

Supported Commands:

python run_pipeline.py FD001

python run_pipeline.py FD002

python run_pipeline.py FD003

python run_pipeline.py FD004

---

# Framework Design Principle

Research Layer:

Produces artifacts.

Framework Layer:

Loads and presents artifacts.

The framework does not retrain models or recompute experimental results.

This preserves reproducibility and reviewer-defensible methodology.

---

# Artifact Standardization

Completed:

results/fd001/frozen_results_v2.txt

results/fd002/frozen_results_v2.txt

results/fd003/frozen_results_v2.txt

results/fd004/frozen_results_v2.txt

---

# Current Stage

Framework Hardening and Documentation

---

# Next Stage

Dashboard Development

Potential Stack:

* Streamlit

Potential Views:

* Dataset Overview
* Official Results
* Metrics
* Uncertainty Analysis
* SHAP Explainability
* Risk Analysis
* Maintenance Recommendations

---

# Final Stage

* Thesis Writing
* Architecture Diagrams
* Results Chapter
* Discussion Chapter
* Journal Manuscript Preparation

---

Last Updated:

June 2026
