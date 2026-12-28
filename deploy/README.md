# Cyberlytics Deployment Guide

## Requirements

- Linux host with Docker and Docker Compose
- Access to the existing Cyberlytics artifact storage
- Sufficient CPU, disk and memory resources
- Python for generating the deployment configuration

## Configure deployment

From the extracted project directory:

    python deploy/configure.py --storage /path/to/Cyberlytics

## Build the container

    docker compose build

## Create an administrator

Before starting the application:

    docker compose run --rm --no-deps cyberlytics python /app/deploy/provision_admin.py

Enter the administrator password when prompted.

## Start Cyberlytics

    docker compose up -d

## Access services

Dashboard:

    http://127.0.0.1:8501

API documentation:

    http://127.0.0.1:8000/docs

## Inspect services

    docker compose ps
    docker compose logs -f cyberlytics

## Stop services

    docker compose down

## Persistent storage

The artifact directory is mounted read-only.

Authentication and runtime information are stored
in a separate Docker volume.

Do not delete the runtime volume unless intentionally
resetting the local administrator database.

## Limitations

Docker execution must be verified on a Docker-capable host.

This deployment is intended for local research use.
It has not undergone independent production security testing.

Model and dataset licensing must be cleared before
commercial or public deployment.
