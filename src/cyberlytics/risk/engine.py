
import math


class VulnerabilityRiskEngine:

    WEIGHTS = {
        "cvss": 0.35,
        "epss": 0.30,
        "kev": 0.25,
        "asset": 0.10,
    }

    def validate(self, value, minimum, maximum):

        if value is None:
            return None

        value = float(value)

        if math.isnan(value):
            return None

        if not math.isfinite(value):
            raise ValueError("Nonfinite risk input")

        if not minimum <= value <= maximum:
            raise ValueError("Risk input outside valid range")

        return value

    def severity(self, score):

        if score >= 80:
            return "CRITICAL"

        if score >= 60:
            return "HIGH"

        if score >= 40:
            return "MEDIUM"

        return "LOW"

    def calculate(
        self,
        cvss_score=None,
        epss_score=None,
        known_exploited=None,
        asset_criticality=None,
    ):

        cvss = self.validate(cvss_score, 0, 10)
        epss = self.validate(epss_score, 0, 1)
        asset = self.validate(asset_criticality, 0, 1)

        if known_exploited is not None:
            if known_exploited not in (True, False):
                raise ValueError("Invalid KEV status")

        values = {
            "cvss": None if cvss is None else cvss / 10,
            "epss": epss,
            "kev": None if known_exploited is None else float(
                known_exploited
            ),
            "asset": asset,
        }

        contributions = {
            name: round(
                self.WEIGHTS[name] * value * 100,
                6,
            )
            for name, value in values.items()
            if value is not None
        }

        coverage = sum(
            self.WEIGHTS[name]
            for name in contributions
        )

        lower = sum(contributions.values())

        upper = min(
            100,
            lower + (1 - coverage) * 100,
        )

        score = round(lower, 4)

        priority = self.severity(score)

        if known_exploited is True:
            priority = max(
                [priority, "HIGH"],
                key=["LOW", "MEDIUM", "HIGH", "CRITICAL"].index,
            )

        return {
            "risk_score": score,
            "risk_upper_bound": round(upper, 4),
            "risk_level": priority,
            "evidence_coverage": round(coverage, 4),
            "contributions": contributions,
            "missing_components": [
                name
                for name, value in values.items()
                if value is None
            ],
            "known_exploited": known_exploited,
            "calibrated_probability": False,
            "requires_review": coverage < 1,
        }

    def assess_vulnerability(
        self,
        vulnerability,
        asset_criticality=None,
    ):

        result = self.calculate(
            cvss_score=vulnerability.get("cvss_score"),
            epss_score=vulnerability.get("epss_score"),
            known_exploited=vulnerability.get(
                "known_exploited"
            ),
            asset_criticality=asset_criticality,
        )

        return {
            "cve_id": vulnerability["cve_id"],
            **result,
        }

    def rank(self, vulnerabilities, asset_criticality=None):

        results = [
            self.assess_vulnerability(
                item,
                asset_criticality,
            )
            for item in vulnerabilities
        ]

        levels = {
            "LOW": 0,
            "MEDIUM": 1,
            "HIGH": 2,
            "CRITICAL": 3,
        }

        return sorted(
            results,
            key=lambda item: (
                -levels[item["risk_level"]],
                -item["risk_score"],
                item["cve_id"],
            ),
        )
