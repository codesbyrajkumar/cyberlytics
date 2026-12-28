
import numpy as np
import pandas as pd

from .diagnostics import predict_labels


class ShapExplanationEngine:

    def __init__(
        self,
        max_samples=8,
        background_samples=32,
        seed=42,
    ):

        if max_samples < 1 or background_samples < 1:
            raise ValueError("Invalid sample configuration")

        self.max_samples = max_samples
        self.background_samples = background_samples
        self.seed = seed

    def _sample(self, features, limit):

        rng = np.random.default_rng(self.seed)

        indices = rng.choice(
            len(features),
            size=min(limit, len(features)),
            replace=False,
        )

        if isinstance(features, pd.DataFrame):
            return features.iloc[indices].copy()

        return np.asarray(features)[indices].copy()

    @staticmethod
    def _transform(model, features):

        steps = getattr(model, "named_steps", {})
        preprocessor = steps.get("preprocessor")

        if preprocessor is None or isinstance(preprocessor, str):

            transformed = (
                features.to_numpy()
                if isinstance(features, pd.DataFrame)
                else np.asarray(features)
            )

            names = (
                list(features.columns)
                if isinstance(features, pd.DataFrame)
                else None
            )

        else:

            transformed = preprocessor.transform(features)

            if hasattr(transformed, "toarray"):
                transformed = transformed.toarray()

            try:
                names = list(
                    preprocessor.get_feature_names_out()
                )
            except (AttributeError, ValueError, TypeError):
                names = None

        transformed = np.asarray(transformed)

        if names is None or len(names) != transformed.shape[1]:

            names = [
                f"feature_{i}"
                for i in range(transformed.shape[1])
            ]

        return transformed, names

    @staticmethod
    def _normalize_shape(values, sample_count, feature_count):

        if isinstance(values, list):
            values = np.stack(values, axis=-1)

        values = np.asarray(values, dtype=float)

        if values.ndim == 2:
            values = values[:, :, None]

        if (
            values.ndim != 3
            or values.shape[0] != sample_count
            or values.shape[1] != feature_count
        ):
            raise ValueError(
                f"Unexpected SHAP shape: {values.shape}"
            )

        if not np.isfinite(values).all():
            raise ValueError("Non-finite SHAP values")

        return values

    @staticmethod
    def _rank(values, names, top_k=15):

        values = np.asarray(values, dtype=float)

        if len(values) > 256:

            groups = {
                f"feature_block_{start}_{min(start + 255, len(values)-1)}":
                float(values[start:start + 256].sum())
                for start in range(0, len(values), 256)
            }

            names = list(groups)
            values = np.asarray(list(groups.values()))

        records = [
            {
                "feature": str(name),
                "absolute_contribution": float(value),
            }
            for name, value in zip(names, values)
        ]

        return sorted(
            records,
            key=lambda record: record["absolute_contribution"],
            reverse=True,
        )[:top_k]

    def explain(self, model, features, threshold=None):

        if len(features) == 0:
            raise ValueError("Empty explanation dataset")

        sample = self._sample(features, self.max_samples)

        probabilities = model.predict_proba(sample)
        predictions = predict_labels(model, sample, threshold)
        classes = np.asarray(model.classes_)

        local_predictions = []

        for index, label in enumerate(predictions):

            class_index = int(
                np.flatnonzero(classes == label)[0]
            )

            local_predictions.append({
                "sample": index,
                "predicted_class": str(label),
                "model_confidence": float(
                    probabilities[index, class_index]
                ),
            })

        report = {
            "available": False,
            "samples": len(sample),
            "local_predictions": local_predictions,
            "global_importance": [],
            "local_importance": [],
            "limitations": [
                "Model confidence is not guaranteed calibrated.",
                "SHAP contributions are not causal explanations.",
            ],
        }

        try:

            import shap

            classifier = getattr(
                model, "named_steps", {}
            ).get("classifier", model)

            transformed, names = self._transform(
                model, sample
            )

            if hasattr(classifier, "coef_"):

                background = self._sample(
                    features,
                    self.background_samples,
                )

                background, _ = self._transform(
                    model,
                    background,
                )

                explainer = shap.LinearExplainer(
                    classifier,
                    background,
                )

                method = "linear_shap"

            else:

                explainer = shap.TreeExplainer(
                    classifier,
                    feature_perturbation="tree_path_dependent",
                )

                method = "tree_shap"

            values = explainer.shap_values(transformed)

            values = self._normalize_shape(
                values,
                transformed.shape[0],
                transformed.shape[1],
            )

            global_values = np.abs(values).mean(axis=(0, 2))

            report["global_importance"] = self._rank(
                global_values,
                names,
            )

            for index, prediction in enumerate(predictions):

                if values.shape[2] == len(classes):

                    target_index = int(
                        np.flatnonzero(classes == prediction)[0]
                    )

                    local_values = np.abs(
                        values[index, :, target_index]
                    )

                    scope = "predicted_class"

                else:

                    local_values = np.abs(
                        values[index]
                    ).mean(axis=1)

                    scope = "available_model_outputs"

                report["local_importance"].append({
                    "sample": index,
                    "output_scope": scope,
                    "features": self._rank(
                        local_values,
                        names,
                        top_k=10,
                    ),
                })

            report["available"] = True
            report["method"] = method
            report["output_scale"] = "model_specific"

        except Exception as error:

            report["reason"] = str(error)
            report["method"] = "unsupported_or_unavailable"

        return report

