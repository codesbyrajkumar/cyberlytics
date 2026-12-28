# Cyberlytics

**AI-powered cyber threat intelligence, machine learning and defensive security analytics.**

[![Cyberlytics CI](https://github.com/codesbyrajkumar/cyberlytics/actions/workflows/ci.yaml/badge.svg)](https://github.com/codesbyrajkumar/cyberlytics/actions/workflows/ci.yaml)

**Research preview · v0.1.0 · Python 3.13 · CPU-first · 525 automated tests**

Cyberlytics combines supervised security classification, unsupervised anomaly detection, vulnerability intelligence, threat correlation, knowledge graphs, explainable AI and retrieval-augmented intelligence within a modular Python platform. Its FastAPI service and authenticated Streamlit dashboard bring research experiments, evidence, model outputs and operational limitations into one interface.

Developed on a CPU-only Google Colab environment, with persistent Google Drive storage and a reproducible research workflow. No paid AI API or dedicated GPU is required for the implemented research pipeline.

> **Research status:** Local application integration, existing held-out benchmark evaluation, authentication, artifact recovery and automated tests have been verified. GitHub Actions is passing. Local Docker execution, a live online backend, independent cross-dataset generalization and production security certification have not been verified. Dataset and model licensing clearance remains outstanding.

## Project at a glance

| Machine learning & research | Threat intelligence & engineering |
|---|---|
| 3 primary benchmark datasets | 4 intelligence sources |
| 24 baseline experiments | 29,751 enriched vulnerability records |
| 4 registered supervised models | 32,048 knowledge graph nodes |
| 1 registered anomaly detector | 36,699 directed graph edges |
| 11 anomaly configurations evaluated | 30,457 indexed documents |
| 1,000 stratified bootstrap repetitions | 384-dimensional sentence embeddings |
| 0 reproduced test-metric mismatches reported | 22 FastAPI paths |
| 525 automated tests | 13 dashboard sections |

## Contents

- [Capabilities](#capabilities)
- [Architecture](#architecture)
- [Datasets and data engineering](#datasets-and-data-engineering)
- [Machine learning and anomaly detection](#machine-learning-and-anomaly-detection)
- [Held-out benchmark results](#held-out-benchmark-results)
- [Threat intelligence and risk analytics](#threat-intelligence-and-risk-analytics)
- [Knowledge graph and research assistant](#knowledge-graph-and-research-assistant)
- [Explainability and reliability](#explainability-and-reliability)
- [Backend and API](#backend-and-api)
- [Dashboard](#dashboard)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Installation and execution](#installation-and-execution)
- [Testing and continuous integration](#testing-and-continuous-integration)
- [Reproducibility and recovery](#reproducibility-and-recovery)
- [Limitations, security and responsible use](#limitations-security-and-responsible-use)
- [Documentation](#documentation)
- [Author](#author)

## Capabilities

| Module | Functionality |
|---|---|
| Network intrusion detection | Binary benign/attack classification and multiclass attack-category classification on authorized network feature records |
| Malware classification | Static EMBER feature-based classification; no malware execution or live binary analysis |
| Phishing classification | Classification of precomputed website metadata; no phishing campaign generation or active credential collection |
| Network anomaly detection | Normal-only training, Isolation Forest and autoencoder comparison, normalized anomaly scores and fixed decision thresholds |
| Threat intelligence | NVD vulnerabilities, CISA KEV, EPSS exploitation scores and MITRE ATT&CK technique metadata |
| Risk analytics | CVSS, EPSS, known exploitation and asset criticality for transparent vulnerability prioritization |
| Correlation and alerts | Time-windowed correlation of authorized events, asset grouping, scores and prioritized alerts |
| Knowledge graph | Directed graph search, statistics and bounded neighborhood exploration |
| NLP and RAG | CPU sentence embeddings, FAISS similarity search, TF-IDF keyword retrieval and extractive evidence-based answers |
| Explainable AI | Validation-based feature importance, grouped permutation importance, sampled SHAP where supported, and calibration diagnostics |
| Application engineering | Authenticated FastAPI endpoints, admin/analyst authorization, model registry and Streamlit visualization |
| Research and recovery | Frozen model evaluation, stratified confidence intervals, latency benchmarks, checksums, source releases and versioned restore points |

## Architecture

```mermaid
flowchart TD
    D[Historical benchmark datasets] --> E[Data engineering and validation]
    E --> T[Training and model evaluation]
    T --> M[(Frozen model registry)]
    T --> X[Explainability and reliability analysis]
    N[Public intelligence feeds] --> F[Verified snapshots and normalization]
    F --> DB[(DuckDB intelligence)]
    DB --> R[Risk scoring and correlation]
    DB --> G[Directed knowledge graph]
    DB --> C[Document corpus]
    C --> H[MiniLM embeddings and TF-IDF]
    H --> I[FAISS hybrid retrieval]
    I --> Q[Extractive research assistant]
    M --> A[FastAPI]
    X --> A
    R --> A
    G --> A
    Q --> A
    A --> U[Authenticated Streamlit dashboard]
    P[(Private persistent artifact storage)] --- M
    P --- DB
    P --- I
    P --- G
```

**Development and inference are deliberately separated.** Data acquisition, feature engineering, training, validation and report generation take place in the research environment. The application consumes persisted, verified artifacts rather than retraining during startup. Authentication and runtime logs are isolated from model and dataset storage.

## Datasets and data engineering

### Primary datasets

| Dataset | Purpose | Evaluated data |
|---|---|---|
| UNSW-NB15 | Binary intrusion, multiclass intrusion and normal-only anomaly detection | 82,332 held-out records per task; the three tasks share a benchmark partition and should not be counted as three independent datasets |
| EMBER 2018 | Static Windows PE malware feature classification | Six training JSONL shards acquired; 2,381-dimensional feature vectors and a 20,000-record held-out evaluation subset |
| UCI Phishing Websites | Phishing classification using website metadata | 11,055 acquired records, 30 features, 5,721 cleaned records; 3,660 train / 916 validation / 1,145 test |

Data engineering includes dataset validation, checksum verification, schema and target inspection, preprocessing, partition persistence, Parquet/DuckDB research storage and overlap checks. Exact cross-partition feature overlap was reported as zero in the implemented intrusion/anomaly and phishing preparation checks. This reduces one source of leakage, but does not prove that all possible leakage or benchmark biases have been eliminated.

The large datasets, extracted features, pretrained weights and trained artifacts are kept in private persistent storage and are **not part of the public source repository**. Obtain authorized dataset copies and review their terms before reproducing training or redistributing artifacts.

## Machine learning and anomaly detection

The supervised experiment suite compared 24 baseline configurations across four detection tasks. Candidate algorithms included dummy baselines, logistic regression, decision trees, random forests, extra trees, histogram gradient boosting and multilayer perceptrons where applicable. Validation-based selection and optimization were performed before final benchmark evaluation.

| Registered task | Selected algorithm | Dataset |
|---|---|---|
| `intrusion_binary` | Histogram Gradient Boosting | UNSW-NB15 |
| `intrusion_multiclass` | Random Forest | UNSW-NB15 |
| `malware` | Histogram Gradient Boosting | EMBER 2018 |
| `phishing` | Extra Trees | UCI Phishing Websites |
| `network_anomaly` | Autoencoder | UNSW-NB15 |

### Anomaly detection experiment

- 20,922 normal-only training records; no anomalies included in normal training.
- 10,000 validation records and 82,332 test records.
- 42 raw input features transformed into 63 features.
- Isolation Forest and autoencoder evaluated across 11 configurations.
- Selected detector: autoencoder, with isolation weight **0.0** and autoencoder weight **1.0**.
- Frozen threshold: **0.707437** on an empirical-percentile anomaly score.

The anomaly score is not a calibrated probability of an attack. The selected model has a substantial held-out false-positive rate and is retained as an experimental detector rather than an autonomous response mechanism.

## Held-out benchmark results

The following are the project's reproduced test-partition results, rounded to four decimal places as recorded in [the model cards](docs/MODEL_CARDS.md).

### Classification and discrimination

| Task | Test records | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | MCC | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Binary intrusion | 82,332 | 0.8551 | 0.8440 | 0.8494 | 0.8523 | 0.7148 | 0.9503 | 0.9615 |
| Multiclass intrusion | 82,332 | 0.6794 | 0.5317 | 0.4611 | 0.7224 | 0.6287 | 0.8283 | 0.4915 |
| Malware | 20,000 | 0.9405 | 0.9405 | 0.9404 | 0.9404 | 0.8810 | 0.9852 | 0.9869 |
| Phishing | 1,145 | 0.9651 | 0.9653 | 0.9650 | 0.9651 | 0.9302 | 0.9950 | 0.9954 |
| Network anomaly | 82,332 | 0.7108 | 0.6874 | 0.6820 | 0.6917 | 0.4306 | 0.5588 | 0.5353 |

MCC is the Matthews correlation coefficient. Multiclass ROC-AUC and average precision are macro-averaged across one-vs-rest class indicators. Average precision is reported as AP, rather than conflated with a trapezoidal PR-AUC estimate. The tasks use different datasets or labels and are not a single head-to-head model competition.

### Error rates, thresholds and statistical uncertainty

| Task | False-positive rate | False-negative rate | Frozen threshold | Macro F1 95% CI |
|---|---:|---:|---:|---|
| Binary intrusion | 26.52% | 4.68% | 0.50 | [0.8466, 0.8518] |
| Multiclass intrusion | N/A | N/A | Argmax | [0.4473, 0.4755] |
| Malware | 5.32% | 6.59% | 0.62 | [0.9370, 0.9438] |
| Phishing | 2.89% | 4.06% | 0.49 | [0.9537, 0.9755] |
| Network anomaly | 54.38% | 8.14% | 0.707437 | [0.6788, 0.6853] |

Binary error rates describe the corresponding benchmark classification thresholds. Anomaly threshold units are percentile scores, not attack probabilities. Multiclass performance is presented with macro/weighted scores and class-level reports instead of a single binary FPR/FNR.

### Findings

- Static malware and phishing classification produced strong scores on their own historical benchmark partitions, with ROC-AUC of **0.9852** and **0.9950**, respectively.
- Binary intrusion discrimination was strong (ROC-AUC **0.9503**), but its false-positive rate of **26.52%** creates an important operational reliability limitation.
- Multiclass weighted F1 (**0.7224**) exceeded macro F1 (**0.4611**). That difference warrants class-level review, especially for minority attack categories.
- The anomaly model's ROC-AUC (**0.5588**) and FPR (**54.38%**) show weak held-out discrimination and a potentially high alert burden. Its limitations are surfaced rather than hidden.

### Research protocol

1. Prepare and persist explicit dataset partitions; perform exact overlap checks.
2. Fit and select models using training and validation information only. Freeze selected parameters and thresholds before the test evaluation.
3. Re-evaluate persisted models on their existing held-out benchmark partitions. Phase 11 reported **zero metric reproduction mismatches**.
4. Calculate accuracy, balanced accuracy, macro precision, macro recall, macro and weighted F1, MCC, ROC-AUC, AP, confusion matrices and per-class metrics.
5. Compare supervised detections with a validation-majority reference. This reference is distinct from the separately trained baseline models.
6. Estimate 95% confidence intervals with 1,000 stratified bootstrap repetitions based on fixed test predictions, conditional on class support.
7. Benchmark CPU inference for batch sizes 1, 32, 128 and 512, recording median and p95 latency, throughput and process RSS change. RSS change is not peak memory.

The detailed evaluation records remain in the research storage under `reports/research_validation/`, including `research_summary.json`, `model_comparison.csv`, `inference_benchmark.csv`, reliability findings and model-specific reports. Existing benchmark partitions are not a fresh prospective external holdout. Independent cross-dataset generalization and operational drift have not been validated.

## Threat intelligence and risk analytics

Cyberlytics ingests and normalizes public security intelligence into a research DuckDB database. Feed artifacts are persisted and checksum-verified to support offline research and repeatable snapshots.

### Verified snapshot counts

Reported from the project's acquisition snapshot on **28 December 2026**; these are historical project counts, not continuously updated global totals.

| Intelligence source | Information contained | Snapshot records |
|---|---|---:|
| NVD | CVE metadata and vulnerability severity in the acquired modified-date window | 27,993 |
| CISA KEV | Known exploited vulnerability records | 1,867 |
| EPSS | Exploitation probability scores | 434,798 |
| MITRE ATT&CK | Tactics and technique metadata | 706 techniques |
| Enriched vulnerability records | Combined vulnerability intelligence and risk-assessment working set | 29,751 |

Risk assessment incorporates available CVSS severity, EPSS scores, known exploitation status and optional asset criticality. Scores support research prioritization and do not imply a verified compromise, an attack forecast for a particular organization or a guarantee of mitigation effectiveness.

| Assessed severity | Vulnerabilities |
|---|---:|
| Critical | 17 |
| High | 1,850 |
| Medium | 29 |
| Low | 27,855 |
| **Total** | **29,751** |

These are the platform's risk-engine categories for the captured data, not a statement about the distribution of all CVEs or official NVD severity labels. Missing feed values and the chosen scoring design affect prioritization.

The threat-correlation demonstration used five explicitly synthetic events and produced three correlated demonstration alerts. Synthetic examples are labeled and are not presented as live security incidents.

## Knowledge graph and research assistant

### Knowledge graph

- **32,048 nodes** and **36,699 directed edges** in the persisted graph.
- Search, graph statistics and bounded neighborhood visualization through the backend and dashboard.
- NetworkX graph representation and relationship-preserving exploration for vulnerability intelligence.

### Retrieval-augmented intelligence

| Component | Implementation |
|---|---|
| Document corpus | 30,457 threat-intelligence documents |
| Semantic encoder | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding dimension | 384 |
| Vector retrieval | CPU FAISS index |
| Keyword retrieval | TF-IDF vectorizer and sparse matrix |
| Retrieval strategy | Hybrid semantic and keyword search |
| Answering | Extractive, evidence-based research assistant |

```mermaid
flowchart LR
    A[Public intelligence snapshot] --> B[Normalized document corpus]
    B --> C[MiniLM embeddings]
    B --> D[TF-IDF]
    C --> E[FAISS retrieval]
    D --> F[Keyword retrieval]
    E --> G[Hybrid result ranking]
    F --> G
    H[User research query] --> G
    G --> I[Relevant passages and source metadata]
    I --> J[Extractive answer]
```

The assistant retrieves relevant evidence and constructs an extractive response. It does not claim to be a fine-tuned generative LLM, an independently validated cybersecurity expert, or a replacement for reading the underlying advisory. Offline retrieval reuses a locally persisted encoder, index, vectorizer and corpus rather than requiring a paid language-model API.

## Explainability and reliability

The analysis layer exposes stored explanation artifacts, grouped permutation importance, sampled SHAP explanations for supported model types, feature importance and validation-based calibration diagnostics (including ECE and Brier score where appropriate). Malware feature explanations can be grouped by EMBER feature families.

Feature importance describes model reliance under a specified evaluation procedure; it does not establish causal evidence of malicious behavior. Calibration diagnostics on validation data do not turn all model scores into reliable production probabilities. Anomaly output is specifically identified as an empirical-percentile score.

The platform reports reliability problems, deployment restrictions and unverified license status alongside model information rather than presenting every selected model as deployment-ready.

## Backend and API

FastAPI serves model metadata and predictions, intelligence, risk analysis, graph access, explanations, authentication and reports. Pydantic supports input validation and OpenAPI documentation.

- Local OpenAPI UI: `http://127.0.0.1:8000/docs`
- OpenAPI schema: `http://127.0.0.1:8000/openapi.json`
- The API implements admin and analyst roles, password hashing, expiring JWT authentication and authenticated route access. The admin account is provisioned separately from source and artifact storage.

### API endpoint inventory — 22 paths

| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/api/v1/auth/token` | Authenticate and obtain access token |
| GET | `/api/v1/auth/me` | Current authenticated user |
| POST | `/api/v1/admin/users` | Administrator user creation |
| GET | `/api/v1/models` | Registered models |
| GET | `/api/v1/models/performance` | Held-out model performance |
| POST | `/api/v1/predict/{model_id}` | Supervised prediction |
| POST | `/api/v1/anomaly/predict` | Anomaly score and prediction |
| GET | `/api/v1/explanations/{model_id}` | Explanation artifacts |
| GET | `/api/v1/intelligence/feeds` | Feed status |
| GET | `/api/v1/intelligence/statistics` | Intelligence database statistics |
| POST | `/api/v1/intelligence/search` | Hybrid semantic retrieval |
| GET | `/api/v1/vulnerabilities` | Vulnerability search/listing |
| GET | `/api/v1/vulnerabilities/{cve_id}` | Vulnerability details |
| GET | `/api/v1/vulnerabilities/{cve_id}/risk` | Vulnerability risk assessment |
| GET | `/api/v1/mitre/techniques` | MITRE ATT&CK technique exploration |
| POST | `/api/v1/analytics/correlate` | Defensive event correlation |
| GET | `/api/v1/graph/summary` | Knowledge graph statistics |
| GET | `/api/v1/graph/search` | Knowledge graph search |
| GET | `/api/v1/graph/neighborhood` | Bounded graph neighborhood |
| POST | `/api/v1/assistant` | Evidence-based research answer |
| GET | `/api/v1/reports` | Available research reports |

See [API.md](docs/API.md) and the [OpenAPI schema](docs/openapi.json) for the complete interface. Example payloads should be taken from OpenAPI or the authorized benchmark samples, not constructed from executable malware or unauthorized network collection.

## Dashboard

The authenticated Streamlit frontend contains 13 sections spanning intelligence overview and feed status, vulnerability and risk analysis, detection workbench, event correlation, model performance, validation diagnostics, explanation artifacts, MITRE exploration, knowledge graph exploration, semantic search, research assistant and reports.

Plotly visualizations support comparative research, performance metrics and knowledge graph exploration. Model inputs can be provided as validated benchmark feature records; outputs retain the relevant task, score type and limitations. The dashboard consumes the API rather than independently loading the entire machine learning stack.

**Local dashboard:** `http://127.0.0.1:8501`

- Administrator credentials are provisioned locally, not distributed in the repository.
- The backend and frontend must both be running for authenticated dashboard operations.
- A cloud-hosted Streamlit frontend alone cannot access the developer's localhost. A separately hosted, reachable HTTPS backend would be required; online backend hosting is not a prerequisite for running the local research system.

## Technology stack

| Layer | Technologies |
|---|---|
| Language and configuration | Python 3.13, Pydantic, YAML, environment variables |
| Data engineering and research | NumPy, Pandas, Polars, DuckDB, PyArrow, Parquet |
| Machine learning | Scikit-learn, Joblib, Threadpoolctl |
| CPU NLP | PyTorch CPU, Sentence Transformers, FAISS, TF-IDF |
| Graph and explainability | NetworkX, SHAP, permutation importance |
| Backend and networking | FastAPI, Uvicorn, HTTPX, Argon2, PyJWT |
| Frontend | Streamlit, Plotly |
| Testing and deployment | Pytest, Docker, Docker Compose, GitHub Actions |
| Research storage and recovery | Google Colab, Google Drive, SHA-256 manifests, versioned source archives |

### CPU-first research environment

| Resource | Observed development configuration |
|---|---|
| Python | 3.13.18 |
| Platform | Linux x86-64, Google Colab |
| Compute | 1 physical CPU core / 2 logical CPU cores |
| Thread limit | 2 |
| RAM | 12.67 GB total; 11.65 GB initially available |
| Temporary disk | 107.72 GB total; 107.61 GB initially free |
| GPU | Unavailable; CPU-first execution |
| Persistent storage | Separate Google Drive research workspace |

These are observed resources, not guaranteed minimum requirements. CPU thread limits, bounded inference batches, lazy reuse of artifacts and selective model caching keep the research workflow practical under constrained compute. The time and memory required to build a fresh environment depend on the selected host and artifacts.

## Repository structure

The published source and the private research workspace are intentionally separate.

```text
cyberlytics/
├── .github/workflows/ci.yaml      # GitHub Actions workflow
├── configs/                       # Research configuration
├── dashboard/
│   ├── app.py                     # Streamlit application
│   ├── client.py                  # Authenticated HTTP client
│   ├── views.py                   # Core research views
│   ├── research_views.py          # Explanation and NLP views
│   ├── advanced_views.py         # Graph, MITRE and model performance
│   └── requirements.txt           # Hosted frontend dependency list
├── deploy/
│   ├── configure.py               # Private deployment configuration
│   ├── launch.py                  # Local API/frontend process manager
│   ├── provision_admin.py         # Administrator provisioning
│   ├── recover.py                 # Standalone source recovery
│   └── README.md                  # Deployment instructions
├── docs/                          # Architecture, model cards, API and recovery
├── requirements/                  # CPU PyTorch, runtime, test and constraint files
├── src/cyberlytics/               # Modular application package
│   ├── core/                      # Configuration and foundational services
│   ├── storage/                   # Artifact persistence and recovery
│   ├── ingestion/                 # Data acquisition and inspection
│   ├── models/                    # Detection models and model registry
│   ├── intelligence/              # Threat intelligence feeds
│   ├── correlation/               # Event correlation
│   ├── risk/                      # Vulnerability risk scoring
│   ├── nlp/                       # Text processing and retrieval
│   ├── rag/                       # Extractive research assistant
│   ├── explainability/            # Model interpretation and diagnostics
│   ├── database/                  # Research repositories
│   ├── security/                  # Authentication and authorization
│   ├── research/                  # Evaluation and confidence intervals
│   └── api/                       # FastAPI application and services
├── tests/unit/                    # Automated tests
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── compose.yaml
├── pyproject.toml
└── README.md
```

Private storage includes `data/`, `artifacts/`, `feeds/`, `manifests/`, `checkpoints/`, `reports/`, `backups/` and `restore_points/`. The source repository excludes large datasets, model weights, runtime databases, JWT secrets and source recovery archives. The directory listing above is a navigation guide to the main implemented modules, not an exhaustive list of every file.

## Installation and execution

### 1. Clone the source

```bash
git clone https://github.com/codesbyrajkumar/cyberlytics.git
cd cyberlytics
```

Use Python 3.13 for closest compatibility with the research dependency snapshot. For local native execution, create an isolated environment:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  -r requirements/torch-cpu.txt
python -m pip install \
  -c requirements/constraints.txt \
  -r requirements/runtime-pins.txt \
  -r requirements/test-pins.txt
python -m pip check
```

The dependency versions match the project research environment; install failures on a different operating system or Python release must be resolved and retested rather than silently loosening every constraint.

### 2. Run tests

The fixture-based test suite can run without publishing or downloading the private research datasets:

```bash
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
python -m pytest -q
```

### 3. Supply authorized inference artifacts

The full backend requires a compatible, verified artifact tree containing the model registry, selected supervised/anomaly model and preprocessor files, intelligence database, graph, NLP corpus and indexes, encoder, explanation artifacts and relevant manifest/restore metadata. A fresh Git clone alone does **not** contain these files. Obtain them through an authorized private research workspace, or reproduce the preparation and training workflow from legitimately acquired datasets.

For the original research workspace, the artifact tree is managed through Google Drive and SHA-256 restore points. Never commit that storage directory, trained weights, runtime databases or credentials to Git.

### 4. Local native execution

With compatible artifacts already available, configure paths and an ephemeral session secret. Run these commands from the repository root in the same shell:

```bash
export PYTHONPATH="$PWD/src:$PWD"
export CYBERLYTICS_STORAGE_ROOT=/absolute/path/to/Cyberlytics
export CYBERLYTICS_RUNTIME_ROOT="$HOME/.cyberlytics-runtime"
export CYBERLYTICS_JWT_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
export CYBERLYTICS_BIND_HOST=127.0.0.1

# First run only: create an administrator with a hidden password prompt.
python -m deploy.provision_admin --username admin

# Start the local API and dashboard together.
python -m deploy.launch
```

Use the same private secret for sessions that must remain valid; generating a new one invalidates previously issued tokens. Never place the secret in the source repository. Runtime storage must be separate from the source tree and persistent artifact tree. If an administrator already exists, do not run provisioning again unnecessarily.

Open the dashboard at `http://127.0.0.1:8501` and the API documentation at `http://127.0.0.1:8000/docs`.

### 5. Docker development configuration

A CPU-only Dockerfile and Compose configuration are included. The image uses a non-root service user, local-only host port mappings, separate runtime storage and a read-only artifact mount. Full container execution still requires verification on a Docker-capable host.

For a compatible full artifact workspace with a valid restore pointer:

```bash
python deploy/configure.py --storage /absolute/path/to/Cyberlytics
docker compose build
docker compose run --rm --no-deps cyberlytics python /app/deploy/provision_admin.py
docker compose up -d
docker compose ps
```

Ensure the container user (UID 10001) can read the selected artifact directory. The generated `.env` is private and excluded from Git. If using a reduced inference-only package instead of a full recovery workspace, configure its storage path privately and verify all runtime dependencies before startup.

```bash
docker compose logs --tail=80 cyberlytics
docker compose down
```

Stopping the stack without `-v` retains the named runtime volume. Do not delete that volume unless intentionally resetting the local authentication data. See [the deployment guide](deploy/README.md).

## Testing and continuous integration

**525 automated tests** were reported for the completed research source release. Testing grew incrementally through all 13 development phases and includes configuration, storage, ingestion, model validation, ML evaluation, anomaly detection, intelligence processing, risk scoring, correlation, retrieval, explainability, authentication, API integration, frontend configuration and recovery integrity.

The [Cyberlytics CI workflow](https://github.com/codesbyrajkumar/cyberlytics/actions/workflows/ci.yaml) provides automated CPU dependency installation, source compilation and Pytest execution. On the recorded repository review, all three workflow runs had succeeded; the most recent passing run was [CI #3](https://github.com/codesbyrajkumar/cyberlytics/actions/runs/52373390010) for the Streamlit frontend dependency update. A passing CI workflow is not evidence of a successfully executed production container or independent security audit.

## Reproducibility and recovery

The project was implemented across 13 research and engineering milestones, with source snapshots and persisted artifacts supporting interrupted Colab sessions.

| Phase | Confirmed research milestone | Tests at milestone |
|---:|---|---:|
| 1 | CPU-first foundation and source/storage initialization | Incremental |
| 2 | Data engineering, dataset integrity, DuckDB, overlap checking | 113 |
| 3 | Supervised machine learning and unified prediction service | 298 |
| 4 | Normal-only anomaly research and selected detector | 343 |
| 5 | Four-source threat intelligence integration | 372 |
| 6 | Risk scoring, correlation and knowledge graph | 408 |
| 7 | Hybrid retrieval and extractive RAG corpus | 433 |
| 8 | Explainability integration and recovery | 449 |
| 9 | FastAPI, authentication and API integration | 479 |
| 10 | Authenticated frontend and advanced research views | 492 |
| 11 | Frozen model reproducibility and statistical validation | 502 |
| 12 | Deployment preparation and local application smoke tests | 520 |
| 13 | Documentation, source release and recovery tests | 525 |

The recovery system uses checksummed archives and versioned snapshot metadata. It validates archive integrity, restricts unsafe archive entries, refuses to overwrite an existing destination and verifies the recovered project root. The private research source release and separate recovery script are kept alongside the persistent research storage.

### Colab recovery

Mount the original authorized Google Drive workspace and invoke its saved recovery script, adjusting paths where required:

```python
from google.colab import drive
from pathlib import Path
import subprocess
import sys

drive.mount('/content/drive')
storage = Path('/content/drive/MyDrive/Cyberlytics')
subprocess.run([
    sys.executable,
    str(storage / 'releases/recover_cyberlytics.py'),
    '--storage', str(storage),
    '--destination', '/content/cyberlytics',
], check=True)
```

This restores source code rather than downloading or retraining models. The original persistent artifacts must still be available, missing dependencies may need installation and local administrator credentials must be provisioned independently. The recovery script does not overwrite an existing directory. See [RECOVERY.md](docs/RECOVERY.md).

## Limitations, security and responsible use

**Cyberlytics is a defensive cybersecurity research system, not a production IDS, malware sandbox, scanner or automated incident-response product.**

- Training/evaluation data are historical benchmarks. Benchmark results do not demonstrate operational effectiveness against current threats.
- Held-out partitions were reused to assess frozen models and are not a fresh external test set. Independent cross-dataset and prospective validation remain outstanding.
- The multiclass results and the elevated binary/anomaly false-positive rates are explicitly reported. Human interpretation and further calibration are required before any consequential response.
- Intelligence depends on acquired snapshot freshness, source availability, completeness and missing values. NVD acquisition covers a limited modified-date window rather than all CVEs.
- The research assistant is extractive and relies on available documents. Treat retrieved content as evidence to review, not trusted instructions or authoritative remediation guidance.
- Local authentication, authorization, request validation, rate limiting and audit metadata have been implemented and exercised. These controls have not undergone a comprehensive independent security assessment. No autonomous containment or remediation is authorized.
- Only load trusted, checksummed serialized model artifacts. Keep credentials, authentication databases, private datasets, real organizational telemetry and runtime logs out of Git and out of public releases.
- Docker configuration is prepared, but a successful live Docker execution and the online backend have not been established as part of the verified research milestone.
- Model cards record `license_verified: False` and `commercial_use: False` for all five registered models. Review source-code, dataset, pretrained model and downstream artifact permissions before redistribution or commercial use. Publication of the source repository does not establish clearance for model weights or datasets.

Use only authorized information, legitimate security benchmarks and public intelligence for defensive analysis. Do not operate against systems or data without permission.

## Documentation

| Document | Purpose |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | System flow and storage design |
| [Model cards](docs/MODEL_CARDS.md) | Selected algorithms, test metrics, error rates, confidence intervals and intended use |
| [API reference](docs/API.md) | Endpoint list |
| [OpenAPI specification](docs/openapi.json) | API schema |
| [Deployment guide](deploy/README.md) | Local CPU container configuration |
| [Recovery guide](docs/RECOVERY.md) | Verified source restoration and checkpoint workflow |
| [Research limitations](docs/LIMITATIONS.md) | Scope, data limitations and unresolved verification |
| [GitHub Actions](https://github.com/codesbyrajkumar/cyberlytics/actions) | Automated test workflow and execution history |

## Author

**Raj Kumar** — independent research and software engineering portfolio project.

- [GitHub: codesbyrajkumar](https://github.com/codesbyrajkumar)
- [Cyberlytics repository](https://github.com/codesbyrajkumar/cyberlytics)

---

*Cyberlytics is built around reproducible research, measurable model behavior and transparent limitations — not unverified claims of production security effectiveness.*
