
import math

from collections import defaultdict
from datetime import datetime, timezone


class ThreatCorrelationEngine:

    SOURCE_WEIGHTS = {
        "intrusion_binary": 0.90,
        "intrusion_multiclass": 0.85,
        "malware": 0.90,
        "phishing": 0.85,
        "network_anomaly": 0.20,
        "vulnerability": 0.70,
    }

    def __init__(self, window_seconds=300):

        if window_seconds < 1:
            raise ValueError("Invalid correlation window")

        self.window_seconds = window_seconds

    def normalize(self, event):

        required = {
            "event_id",
            "asset_id",
            "source",
            "timestamp",
            "score",
        }

        if not required.issubset(event):
            raise ValueError("Missing event fields")

        source = event["source"]

        if source not in self.SOURCE_WEIGHTS:
            raise ValueError("Unknown event source")

        score = float(event["score"])

        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid event score")

        timestamp = datetime.fromisoformat(
            str(event["timestamp"]).replace("Z", "+00:00")
        )

        if timestamp.tzinfo is None:
            raise ValueError("Timezone required")

        timestamp = timestamp.astimezone(timezone.utc)

        event_id = str(event["event_id"]).strip()
        asset_id = str(event["asset_id"]).strip()

        if not event_id or not asset_id:
            raise ValueError("Empty event or asset identifier")

        return {
            **event,
            "event_id": event_id,
            "asset_id": asset_id,
            "timestamp": timestamp.isoformat(),
            "score": score,
            "epoch": timestamp.timestamp(),
        }

    def priority(self, score):

        if score >= 85:
            return "CRITICAL"

        if score >= 65:
            return "HIGH"

        if score >= 35:
            return "MEDIUM"

        return "LOW"

    def correlate(self, events):

        groups = defaultdict(list)

        seen = {}

        for raw in events:

            event = self.normalize(raw)

            identifier = event["event_id"]

            if identifier in seen:

                if seen[identifier] != event:
                    raise ValueError("Conflicting duplicate event")

                continue

            seen[identifier] = event

            bucket = int(
                event["epoch"] // self.window_seconds
            )

            groups[
                (event["asset_id"], bucket)
            ].append(event)

        alerts = []

        for (asset, bucket), records in groups.items():

            source_scores = {}

            for event in records:

                source = event["source"]

                weighted = (
                    event["score"]
                    * self.SOURCE_WEIGHTS[source]
                )

                source_scores[source] = max(
                    weighted,
                    source_scores.get(source, 0),
                )

            families = {}

            for source, score in source_scores.items():

                family = (
                    "intrusion"
                    if source.startswith("intrusion_")
                    else source
                )

                families[family] = max(
                    families.get(family, 0),
                    score,
                )

            base_score = max(families.values())

            corroboration_bonus = min(
                0.10,
                0.05 * max(0, len(families) - 1),
            )

            score = round(
                min(
                    100,
                    (base_score + corroboration_bonus) * 100,
                ),
                4,
            )

            if set(source_scores) == {"network_anomaly"}:
                score = min(score, 20)

            alerts.append({
                "alert_id": f"{asset}:{bucket}",
                "asset_id": asset,
                "window_start": datetime.fromtimestamp(
                    bucket * self.window_seconds,
                    tz=timezone.utc,
                ).isoformat(),
                "window_end": datetime.fromtimestamp(
                    (bucket + 1) * self.window_seconds,
                    tz=timezone.utc,
                ).isoformat(),
                "event_count": len(records),
                "event_ids": sorted(
                    item["event_id"]
                    for item in records
                ),
                "sources": sorted(source_scores),
                "source_scores": source_scores,
                "evidence_families": sorted(families),
                "priority_score": score,
                "priority": self.priority(score),
                "human_review_required": True,
                "automated_blocking": False,
                "calibrated_probability": False,
            })

        return sorted(
            alerts,
            key=lambda item: (
                -item["priority_score"],
                item["alert_id"],
            ),
        )
