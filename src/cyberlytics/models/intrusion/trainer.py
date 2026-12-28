
import time
import warnings

import numpy as np

from threadpoolctl import threadpool_limits

from cyberlytics.models.intrusion.factory import (
    build_pipeline,
)

from cyberlytics.models.intrusion.metrics import (
    ClassificationMetrics,
)


class ModelTrainer:

    def __init__(self, seed=42, threads=2):

        self.seed = seed
        self.threads = threads
        self.metrics = ClassificationMetrics()

    def train(
        self,
        model_name,
        X_train,
        y_train,
        X_validation,
        y_validation,
        parameters=None,
    ):

        pipeline = build_pipeline(
            model_name,
            seed=self.seed,
            threads=self.threads,
        )

        if parameters:

            pipeline.set_params(**{
                f"classifier__{key}": value
                for key, value in parameters.items()
            })

        with threadpool_limits(limits=self.threads):

            with warnings.catch_warnings(record=True) as captured:

                warnings.simplefilter("always")

                started = time.perf_counter()

                pipeline.fit(
                    X_train,
                    y_train,
                )

                training_seconds = (
                    time.perf_counter() - started
                )

            predictions = pipeline.predict(
                X_validation
            )

            probabilities = None

            classes = pipeline.classes_

            if set(classes.tolist()) == {0, 1}:

                positive_index = int(
                    np.where(classes == 1)[0][0]
                )

                probabilities = pipeline.predict_proba(
                    X_validation
                )[:, positive_index]

        metrics = self.metrics.evaluate(
            y_validation,
            predictions,
            probabilities,
        )

        report = {
            "model": model_name,
            "seed": self.seed,
            "threads": self.threads,
            "training_records": len(X_train),
            "validation_records": len(X_validation),
            "training_seconds": training_seconds,
            "metrics": metrics,
            "warnings": [
                str(item.message)
                for item in captured
            ],
        }

        return pipeline, report
