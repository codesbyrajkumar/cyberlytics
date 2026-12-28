
import time
import warnings
import numpy as np

from threadpoolctl import threadpool_limits

from cyberlytics.models.phishing.factory import (
    build_phishing_pipeline,
)

from cyberlytics.models.intrusion.metrics import (
    ClassificationMetrics,
)


class PhishingTrainer:

    def __init__(self, seed=42, threads=2):

        self.seed = seed
        self.threads = threads

    def train(
        self,
        name,
        X_train,
        y_train,
        X_validation,
        y_validation,
        parameters=None,
    ):

        pipeline = build_phishing_pipeline(
            name,
            self.seed,
            self.threads,
        )

        if parameters:

            pipeline.set_params(**{
                f"classifier__{key}": value
                for key, value in parameters.items()
            })

        with threadpool_limits(limits=self.threads):

            with warnings.catch_warnings(
                record=True
            ) as captured:

                warnings.simplefilter("always")

                started = time.perf_counter()

                pipeline.fit(X_train, y_train)

                training_seconds = (
                    time.perf_counter() - started
                )

            predictions = pipeline.predict(
                X_validation
            )

            positive_index = list(
                pipeline.classes_
            ).index(1)

            probabilities = pipeline.predict_proba(
                X_validation
            )[:, positive_index]

        metrics = ClassificationMetrics().evaluate(
            y_validation,
            predictions,
            probabilities,
        )

        return pipeline, {
            "model": name,
            "seed": self.seed,
            "threads": self.threads,
            "training_records": len(y_train),
            "validation_records": len(y_validation),
            "training_seconds": training_seconds,
            "metrics": metrics,
            "warnings": [
                str(item.message)
                for item in captured
            ],
        }
