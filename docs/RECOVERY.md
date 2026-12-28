# Cyberlytics Recovery

## Persistent storage

/content/drive/MyDrive/Cyberlytics

## Recovery script

releases/recover_cyberlytics.py

## Fresh Colab runtime

1. Mount Google Drive.
2. Run the standalone recovery script.
3. Restore the project into /content/cyberlytics.
4. Install missing compatible dependencies.
5. Verify the automated tests.
6. Reinitialize local authentication if necessary.

Dataset and model artifacts remain in persistent storage.

The recovery script verifies source and snapshot checksums
before extracting the project.

Recovery does not overwrite an existing destination.

Administrator passwords and runtime JWT secrets are not
included in the source backup.

## Verify without restoring

    python recover_cyberlytics.py --storage /path/to/Cyberlytics --verify-only

## Restore

    python recover_cyberlytics.py --storage /path/to/Cyberlytics --destination /path/to/source
