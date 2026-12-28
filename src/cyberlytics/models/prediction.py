
import numpy as np
import pandas as pd

from threadpoolctl import threadpool_limits


class PredictionService:

    def __init__(self, registry, threads=2):

        if threads < 1:

            raise ValueError("Invalid thread count")

        self.registry = registry
        self.threads = threads

    def prepare(self, specification, features):

        if specification.model_id.startswith("intrusion"):

            if not isinstance(features, pd.DataFrame):

                raise ValueError(
                    "Intrusion models require named features"
                )

            if not features.columns.is_unique:

                raise ValueError(
                    "Duplicate input columns"
                )

            if set(features.columns) != set(
                specification.feature_columns
            ):

                raise ValueError(
                    "Invalid intrusion schema"
                )

            prepared = features[
                specification.feature_columns
            ].copy()

            if len(prepared) == 0:

                raise ValueError("Empty input")

            return prepared

        if isinstance(features, pd.DataFrame):

            if specification.feature_columns is None:

                raise ValueError(
                    "Positional feature matrix required"
                )

            if not features.columns.is_unique:

                raise ValueError(
                    "Duplicate input columns"
                )

            if set(features.columns) != set(
                specification.feature_columns
            ):

                raise ValueError(
                    "Invalid feature schema"
                )

            features = features[
                specification.feature_columns
            ].to_numpy(dtype=np.float32)

        else:

            features = np.asarray(
                features,
                dtype=np.float32,
            )

        if features.ndim != 2:

            raise ValueError(
                "Expected two-dimensional matrix"
            )

        if features.shape[1] != specification.feature_count:

            raise ValueError(
                "Invalid feature dimensions"
            )

        if len(features) == 0:

            raise ValueError("Empty input")

        if not np.isfinite(features).all():

            raise ValueError("Nonfinite features")

        return features

    def predict(self, model_id, features):

        specification = self.registry.get(model_id)

        prepared = self.prepare(
            specification,
            features,
        )

        model = self.registry.load(model_id)

        classes = np.asarray(model.classes_)

        with threadpool_limits(limits=self.threads):

            probabilities = model.predict_proba(
                prepared
            )

        if specification.task == "binary_classification":

            positive_index = list(classes).index(1)

            positive_probabilities = probabilities[
                :, positive_index
            ]

            predictions = (
                positive_probabilities
                >= specification.decision_threshold
            ).astype(np.int8)

            confidence = np.where(
                predictions == 1,
                positive_probabilities,
                1 - positive_probabilities,
            )

            result = {
                "positive_probabilities": (
                    positive_probabilities.tolist()
                ),
                "decision_threshold": (
                    specification.decision_threshold
                ),
            }

        else:

            indices = probabilities.argmax(axis=1)

            predictions = classes[indices]

            confidence = probabilities[
                np.arange(len(indices)),
                indices,
            ]

            result = {
                "decision_threshold": None,
            }

        result.update({
            "model_id": model_id,
            "model_name": specification.model_name,
            "model_version": specification.version,
            "dataset_id": specification.dataset_id,
            "records": len(prepared),
            "predictions": predictions.tolist(),
            "confidence": confidence.tolist(),
            "classes": classes.tolist(),
            "probabilities": probabilities.tolist(),
            "probability_calibration_verified": False,
        })

        return result
