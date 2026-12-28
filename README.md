# Cyberlytics

Cybersecurity Intelligence, Machine Learning and Analytics Platform

## Overview

Cyberlytics is a CPU-first cybersecurity research platform
integrating machine learning, anomaly detection, vulnerability
intelligence, knowledge graphs, explainable AI, and
retrieval-augmented threat intelligence.

The platform provides a FastAPI backend and an authenticated
Streamlit dashboard.

## Core capabilities

- Binary network intrusion detection
- Multiclass intrusion classification
- Malware classification using extracted EMBER features
- Phishing website classification
- Network anomaly detection
- Vulnerability intelligence and enrichment
- CVSS, EPSS and KEV-based risk assessment
- Threat correlation and alert prioritization
- MITRE ATT&CK intelligence exploration
- Knowledge graph exploration
- Semantic and keyword retrieval
- Extractive research assistant
- Explainable machine learning
- Model performance and reliability analytics

## Project statistics

| Component | Count |
|---|---:|
| Primary machine learning datasets | 3 |
| Baseline experiments | 24 |
| Supervised detection models | 4 |
| Selected anomaly detector | 1 |
| Intelligence sources | 4 |
| Vulnerabilities assessed | 29,751 |
| Knowledge graph nodes | 32,048 |
| Knowledge graph edges | 36,699 |
| RAG documents | 30,457 |
| API paths | 22 |
| Dashboard sections | 13 |
| Automated tests | 525 |

## Held-out benchmark performance

| Detection task | Model | Accuracy | Macro F1 | ROC-AUC |
|---|---|---:|---:|---:|
| intrusion_binary | hist_gradient_boosting | 0.8551 | 0.8494 | 0.9503 |
| intrusion_multiclass | random_forest | 0.6794 | 0.4611 | 0.8283 |
| malware | hist_gradient_boosting | 0.9405 | 0.9404 | 0.9852 |
| phishing | extra_trees | 0.9651 | 0.9650 | 0.9950 |
| network_anomaly | autoencoder | 0.7108 | 0.6820 | 0.5588 |

The models were evaluated on existing held-out benchmark
partitions using frozen model parameters and thresholds.

Results from different detection tasks are not directly
comparable as a single ranking.

## Technology stack

Python, NumPy, Pandas, Polars, DuckDB, PyArrow,
Scikit-learn, PyTorch, FAISS, Sentence Transformers,
FastAPI, Streamlit, NetworkX, Plotly, Docker and Pytest.

## Datasets and intelligence sources

- UNSW-NB15
- EMBER 2018 extracted features
- UCI Phishing Websites
- NVD
- CISA Known Exploited Vulnerabilities
- EPSS
- MITRE ATT&CK

The original datasets and trained model artifacts are
not distributed in the source release.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Model cards](docs/MODEL_CARDS.md)
- [API reference](docs/API.md)
- [Deployment guide](deploy/README.md)
- [Recovery guide](docs/RECOVERY.md)
- [Research limitations](docs/LIMITATIONS.md)

## Research status

This project is a research preview.

Local application behavior, benchmark evaluation,
authentication and automated tests have been verified.

Independent cross-dataset validation, production security
assessment, Docker execution and remote CI execution
remain outstanding.

Commercial use requires verification of dataset,
model and software licensing.

## Author

Raj Kumar
