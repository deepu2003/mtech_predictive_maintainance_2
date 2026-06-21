# Framework Architecture

## Objective

The framework provides a unified interface for executing and analyzing predictive maintenance results across all NASA CMAPSS datasets (FD001–FD004).

The framework does not retrain models or recompute experimental results.

Instead, it loads and presents previously generated artifacts from the frozen experimental phase.

---

## Architecture

run_pipeline.py

↓

Predictor

↓

Frozen Results

↓

Metrics

↓

Uncertainty

↓

Explainability

↓

Risk

↓

Recommendation

---

## Components

### Predictor

Loads dataset-specific configuration.

### Frozen Results

Loads the official frozen experimental record.

### Metrics

Loads detailed evaluation metrics.

### Uncertainty

Loads uncertainty-estimation artifacts.

### Explainability

Loads SHAP explainability artifacts.

### Risk

Loads risk-scoring results.

### Recommendation

Loads maintenance recommendation outputs.

---

## Supported Datasets

FD001

FD002

FD003

FD004

---

## Design Principle

Experimental scripts remain frozen.

The framework operates exclusively on generated artifacts to preserve reproducibility and reviewer-defensible methodology.
