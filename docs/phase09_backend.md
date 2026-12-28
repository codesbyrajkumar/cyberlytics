# Phase 9 — Backend Engineering

## Implemented

- FastAPI REST application factory.
- JWT authentication and Argon2 password hashing.
- Admin and analyst authorization.
- Read-only DuckDB intelligence repository.
- Four supervised inference tasks.
- Experimental network anomaly inference.
- Vulnerability search and risk assessment.
- Threat event correlation.
- Offline semantic search and extractive RAG.
- Explanation reports, feed status and report index.
- Local request limits and request audit metadata.
- OpenAPI documentation.

## Configuration

Set CYBERLYTICS_STORAGE_ROOT and CYBERLYTICS_JWT_SECRET.
Development user accounts must be provisioned separately.
The runtime authentication database and logs are local.

Start a configured local application using:

    PYTHONPATH=src uvicorn cyberlytics.api.bootstrap:create_local_app --factory --host 127.0.0.1 --port 8000

## Limitations

- Anomaly detection is experimental and research-only.
- Credential and password data are not backed up in source archives.
- Rate limits are process-local.
- Audit logs contain request metadata, not full account activity.
- Production hosting, TLS and database configuration remain pending.
- Persistent incident history and dedicated IOC ingestion are not implemented here.

API paths verified: 17
