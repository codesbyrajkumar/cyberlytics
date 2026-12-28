
import re

from datetime import datetime, timezone
from uuid import uuid4


class ExperimentTracker:

    def __init__(self, storage):

        self.storage = storage

    def save(self, report, task, dataset_id):

        if not re.fullmatch(
            r"[a-z0-9_]+",
            task,
        ):
            raise ValueError("Invalid task")

        if not re.fullmatch(
            r"[a-z0-9_]+",
            dataset_id,
        ):
            raise ValueError("Invalid dataset ID")

        experiment_id = uuid4().hex

        record = {
            "experiment_id": experiment_id,
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "dataset_id": dataset_id,
            "task": task,
            **report,
        }

        relative_path = (
            f"experiments/intrusion/{dataset_id}/"
            f"{task}/{experiment_id}.json"
        )

        self.storage.write_json(
            relative_path,
            record,
        )

        return record

    def leaderboard(self, experiments):

        rows = []

        for experiment in experiments:

            metrics = experiment["metrics"]

            rows.append({
                "experiment_id": experiment[
                    "experiment_id"
                ],
                "model": experiment["model"],
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics[
                    "balanced_accuracy"
                ],
                "f1_macro": metrics["f1_macro"],
                "f1_weighted": metrics["f1_weighted"],
                "roc_auc": metrics.get("roc_auc"),
                "average_precision": metrics.get(
                    "average_precision"
                ),
                "false_positive_rate": metrics.get(
                    "false_positive_rate"
                ),
                "training_seconds": experiment[
                    "training_seconds"
                ],
            })

        return sorted(
            rows,
            key=lambda row: (
                -row["f1_macro"],
                -row["balanced_accuracy"],
                row["model"],
            ),
        )
