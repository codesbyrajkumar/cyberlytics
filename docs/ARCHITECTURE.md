# Cyberlytics System Architecture

```mermaid
flowchart TD
    D[Research Datasets] --> E[Data Engineering]
    E --> M[Machine Learning Models]
    E --> N[Anomaly Detection]
    I[Threat Intelligence Feeds] --> T[Intelligence Database]
    T --> R[Risk Engine]
    T --> K[Knowledge Graph]
    T --> S[Semantic Retrieval and RAG]
    M --> A[FastAPI Backend]
    N --> A
    R --> A
    K --> A
    S --> A
    M --> X[Explainability Engine]
    X --> A
    A --> F[Authenticated Dashboard]
```

## Storage architecture

Large datasets, model artifacts, intelligence snapshots,
databases, reports and recovery checkpoints are stored
in persistent artifact storage.

Authentication databases, runtime logs and credentials
are isolated from the distributed source package.

## Deployment architecture

The local deployment configuration uses a CPU-only
Docker container with FastAPI and Streamlit processes.

Persistent artifacts are mounted read-only.

Host-facing ports are restricted to localhost in the
provided Docker Compose configuration.

## Reproducibility

Frozen models, SHA-256 artifact manifests, dataset
partitions, research reports, source backups and versioned
restore points support reproducible research.
