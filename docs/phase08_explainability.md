# Phase 8 — Explainable AI

## Methods

- Native feature importance and absolute coefficients.
- Grouped permutation importance.
- Tree SHAP and Linear SHAP where supported.
- Local sample explanations.
- Expected calibration error, Brier score and log loss.
- Reliability curves.
- Checksum-verified explanation service.

## Configuration

- SHAP version: 0.54.1
- CPU thread limit: 2.
- SHAP maximum samples: 8.
- Permutation maximum samples: 512.
- Calibration maximum samples: 1024.
- Evaluation partition: validation.

## Limitations

Explanations describe model behavior, not causality.
Calibration is evaluated but not modified.
Wide feature vectors use contiguous position-based groups.
The anomaly model is not included in these attribution experiments.
The risk adapter is tested on synthetic input; live integration is pending.
