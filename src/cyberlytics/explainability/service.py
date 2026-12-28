
import hashlib
import json
import math

from pathlib import Path
from dataclasses import asdict, is_dataclass
from collections.abc import Mapping


def explain_risk_assessment(assessment):

    if hasattr(assessment, "model_dump"):
        data = assessment.model_dump(mode="json")

    elif is_dataclass(assessment):
        data = asdict(assessment)

    elif isinstance(assessment, Mapping):
        data = dict(assessment)

    else:
        raise TypeError("Unsupported risk assessment")

    score = data.get("risk_score", data.get("score"))

    if score is None:
        raise ValueError("Risk score missing")

    score = float(score)

    if not math.isfinite(score) or not 0 <= score <= 100:
        raise ValueError("Invalid risk score")

    category = data.get(
        "category",
        data.get("risk_category", data.get("risk_level")),
    )

    if hasattr(category, "value"):
        category = category.value

    return {
        "risk_score": score,
        "category": category,
        "confidence": data.get("confidence"),
        "evidence": data.get(
            "evidence",
            data.get("supporting_evidence"),
        ),
        "explanation": data.get(
            "explanation",
            data.get("reasons"),
        ),
        "recommendation": data.get(
            "recommendation",
            data.get("recommended_action"),
        ),
        "calibrated_probability": False,
        "score_modified": False,
    }


class ExplanationService:

    MODEL_IDS = (
        "intrusion_binary",
        "intrusion_multiclass",
        "malware",
        "phishing",
    )

    def __init__(self, storage_root):

        self.storage_root = Path(storage_root)

        self.report_root = (
            self.storage_root / "reports/explainability"
        )

    def list_models(self):
        return list(self.MODEL_IDS)

    def get_report(self, model_id):

        if model_id not in self.MODEL_IDS:
            raise KeyError(f"Unknown model: {model_id}")

        manifest = json.loads(
            (self.report_root / "manifest.json").read_text()
        )

        path = self.report_root / f"{model_id}.json"

        relative = str(
            path.relative_to(self.storage_root)
        )

        entry = next(
            (
                item for item in manifest["artifacts"]
                if item["relative_path"] == relative
            ),
            None,
        )

        if entry is None:
            raise ValueError("Report missing from manifest")

        payload = path.read_bytes()

        actual = hashlib.sha256(payload).hexdigest()

        if actual != entry["sha256"]:
            raise ValueError("Report checksum mismatch")

        report = json.loads(payload)

        if report["model_id"] != model_id:
            raise ValueError("Model identity mismatch")

        return report

    def get_calibration(self, model_id):
        return self.get_report(model_id)["calibration"]

    def get_feature_importance(self, model_id):
        return self.get_report(model_id)["permutation"]

    def get_shap(self, model_id):
        return self.get_report(model_id)["shap"]

    def explain_risk(self, assessment):
        return explain_risk_assessment(assessment)

