# Reviewer Defensibility Audit

## Methodology Audit

### Data Leakage

Engine-level train/validation split used.

Status:
PASS

Reason:
Training and validation engines are separated before window generation.

---

### Scaling Leakage

Status:
PASS

Reason:
MinMaxScaler fitted only on training data.

Test data never used during fitting.

---

### Test Set Contamination

Status:
PASS

Reason:
NASA test set used only during final evaluation.

Never used during training.

---

### Checkpoint Integrity

Status:
PASS

Reason:
Best validation model saved using ModelCheckpoint.

Evaluation performed using frozen saved models.

---

## Explainability Audit

### SHAP Usage

Status:
PASS

Reason:
SHAP used for feature importance interpretation only.

No causal claims made.

---

## Uncertainty Audit

### Monte Carlo Dropout

Status:
PASS

Reason:
100 stochastic forward passes performed.

Positive uncertainty-error correlation observed across all datasets.

---

## Recommendation Layer Audit

### Maintenance Recommendations

Status:
PASS

Reason:
Recommendations are rule-based decision support.

No maintenance optimization claims.

No autonomous decision-making claims.

---

## Novelty Audit

### Safe Novelty Claim

The contribution is not a new predictive model.

The contribution is the integration of:

* RUL prediction
* SHAP explainability
* Uncertainty estimation
* Composite risk scoring
* Maintenance recommendations

within a unified predictive maintenance framework.

---

## Potential Reviewer Questions

To Be Expanded

---

## Remaining Risks

To Be Expanded

