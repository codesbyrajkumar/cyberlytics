# Cyberlytics Model Cards

All results describe existing held-out research benchmarks.

## intrusion_binary

- Algorithm: hist_gradient_boosting
- Dataset: unsw_nb15
- Test records: 82,332
- Accuracy: 0.8551
- Balanced accuracy: 0.8440
- Macro F1: 0.8494
- Weighted F1: 0.8523
- MCC: 0.7148
- ROC-AUC: 0.9503
- Average precision: 0.9615
- False-positive rate: 0.2652
- False-negative rate: 0.0468
- Macro F1 95% confidence interval: 0.8466 to 0.8518
- Decision threshold: 0.49999999999999994
- License verified: False
- Commercial use cleared: False

### Intended use

Offline cybersecurity research and decision support.

### Restrictions

Not independently approved for production security enforcement or autonomous remediation.

## intrusion_multiclass

- Algorithm: random_forest
- Dataset: unsw_nb15
- Test records: 82,332
- Accuracy: 0.6794
- Balanced accuracy: 0.5317
- Macro F1: 0.4611
- Weighted F1: 0.7224
- MCC: 0.6287
- ROC-AUC: 0.8283
- Average precision: 0.4915
- False-positive rate: N/A
- False-negative rate: N/A
- Macro F1 95% confidence interval: 0.4473 to 0.4755
- Decision threshold: None
- License verified: False
- Commercial use cleared: False

### Intended use

Offline cybersecurity research and decision support.

### Restrictions

Not independently approved for production security enforcement or autonomous remediation.

## malware

- Algorithm: hist_gradient_boosting
- Dataset: ember2018
- Test records: 20,000
- Accuracy: 0.9405
- Balanced accuracy: 0.9405
- Macro F1: 0.9404
- Weighted F1: 0.9404
- MCC: 0.8810
- ROC-AUC: 0.9852
- Average precision: 0.9869
- False-positive rate: 0.0532
- False-negative rate: 0.0659
- Macro F1 95% confidence interval: 0.9370 to 0.9438
- Decision threshold: 0.62
- License verified: False
- Commercial use cleared: False

### Intended use

Offline cybersecurity research and decision support.

### Restrictions

Not independently approved for production security enforcement or autonomous remediation.

## phishing

- Algorithm: extra_trees
- Dataset: uci_phishing
- Test records: 1,145
- Accuracy: 0.9651
- Balanced accuracy: 0.9653
- Macro F1: 0.9650
- Weighted F1: 0.9651
- MCC: 0.9302
- ROC-AUC: 0.9950
- Average precision: 0.9954
- False-positive rate: 0.0289
- False-negative rate: 0.0406
- Macro F1 95% confidence interval: 0.9537 to 0.9755
- Decision threshold: 0.48999999999999994
- License verified: False
- Commercial use cleared: False

### Intended use

Offline cybersecurity research and decision support.

### Restrictions

Not independently approved for production security enforcement or autonomous remediation.

## network_anomaly

- Algorithm: autoencoder
- Dataset: unsw_nb15
- Test records: 82,332
- Accuracy: 0.7108
- Balanced accuracy: 0.6874
- Macro F1: 0.6820
- Weighted F1: 0.6917
- MCC: 0.4306
- ROC-AUC: 0.5588
- Average precision: 0.5353
- False-positive rate: 0.5438
- False-negative rate: 0.0814
- Macro F1 95% confidence interval: 0.6788 to 0.6853
- Decision threshold: 0.707437147500239
- License verified: False
- Commercial use cleared: False

### Intended use

Offline cybersecurity research and decision support.

### Restrictions

Not independently approved for production security enforcement or autonomous remediation.

**Reliability warning:** Elevated false-positive rate. The anomaly score is not a calibrated attack probability.
