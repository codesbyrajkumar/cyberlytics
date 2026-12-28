
import hashlib
import json

import pytest

from cyberlytics.explainability.service import (
    ExplanationService,
    explain_risk_assessment,
)


@pytest.fixture
def service(tmp_path):

    root = tmp_path / "reports/explainability"
    root.mkdir(parents=True)

    report = {
        "model_id": "malware",
        "calibration": {"ece": 0.1},
        "permutation": {},
        "shap": {},
    }

    payload = json.dumps(report).encode()

    path = root / "malware.json"
    path.write_bytes(payload)

    manifest = {
        "artifacts": [{
            "relative_path": str(path.relative_to(tmp_path)),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }]
    }

    (root / "manifest.json").write_text(
        json.dumps(manifest)
    )

    return ExplanationService(tmp_path)


def test_report_loading(service):
    assert service.get_report("malware")["model_id"] == "malware"


def test_calibration_loading(service):
    assert service.get_calibration("malware")["ece"] == 0.1


def test_unknown_model(service):

    with pytest.raises(KeyError):
        service.get_report("unknown")


def test_checksum_mismatch(service):

    (service.report_root / "malware.json").write_text("{}")

    with pytest.raises(ValueError):
        service.get_report("malware")


def test_risk_preserved():

    result = explain_risk_assessment({
        "score": 75,
        "category": "HIGH",
    })

    assert result["risk_score"] == 75
    assert not result["score_modified"]


def test_invalid_risk():

    with pytest.raises(ValueError):
        explain_risk_assessment({"score": 200})

