# Metric Reconciliation Report

## Purpose

This document explains the presence of two different FD001 result sets observed during project development and establishes the official metrics to be used throughout the thesis.

---

## Background

During the development of the predictive maintenance framework, two FD001 performance records were observed.

### Historical Benchmark

MAE = 11.9005

RMSE = 15.9347

These values were recorded during the model-selection phase when comparing the LSTM model against the CNN+Transformer model.

---

### Frozen Final Result

MAE = 11.2679

RMSE = 15.3502

These values were obtained from the final frozen FD001 model used throughout the completed framework.

---

## Investigation Performed

To identify the source of the discrepancy, the following verification was performed.

### Model 1

saved_models/FD001_lstm_final.keras

Evaluation Result:

MAE = 11.2679

RMSE = 15.3502

---

### Model 2

saved_models/lstm_engine_split_final.keras

Evaluation Result:

MAE = 11.2679

RMSE = 15.3502

---

## Findings

Both model artifacts produced identical evaluation results when tested using:

* FD001 dataset
* Same evaluation script
* Same preprocessing pipeline
* Same test set

Therefore, the discrepancy is not caused by differences between the currently stored frozen model artifacts.

The historical benchmark values do not originate from the current frozen model versions and most likely correspond to an earlier project stage, training run, checkpoint, or evaluation configuration that was superseded during later project refinement.

---

## Official Thesis Metrics

The following FD001 metrics are designated as the canonical results for the thesis.

MAE = 11.2679

RMSE = 15.3502

These values shall be used in:

* Thesis result tables
* Cross-dataset comparison tables
* SHAP analysis discussion
* Uncertainty analysis discussion
* Risk-scoring analysis
* Maintenance recommendation analysis
* Dashboard visualizations
* Final project documentation

---

## Historical Benchmark Usage

The historical benchmark values:

MAE = 11.9005

RMSE = 15.9347

are retained only for documenting the earlier model-selection process between:

* LSTM
* CNN+Transformer

They should not be used as the final FD001 performance metrics elsewhere in the thesis.

---

## Final Decision

Canonical FD001 Result:

MAE = 11.2679

RMSE = 15.3502

Decision Status:

RESOLVED

Date:

June 2026

