
import numpy as np

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    RobustScaler,
    OneHotEncoder,
)


class AnomalyPreprocessor:

    def __init__(
        self,
        numerical_columns,
        categorical_columns,
    ):

        self.numerical_columns = list(numerical_columns)
        self.categorical_columns = list(categorical_columns)

        self.feature_columns = (
            self.numerical_columns
            + self.categorical_columns
        )

        if not self.feature_columns:

            raise ValueError("Empty feature schema")

        if len(set(self.feature_columns)) != len(self.feature_columns):

            raise ValueError("Duplicate feature columns")

        numerical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True,
                ),
            ),
            (
                "scaler",
                RobustScaler(),
            ),
        ])

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                    missing_values=None,
                    keep_empty_features=True,
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ])

        self.transformer = ColumnTransformer([
            (
                "numerical",
                numerical_pipeline,
                self.numerical_columns,
            ),
            (
                "categorical",
                categorical_pipeline,
                self.categorical_columns,
            ),
        ], remainder="drop", sparse_threshold=0)

        self.fitted = False

    def prepare(self, features):

        if not features.columns.is_unique:

            raise ValueError("Duplicate input columns")

        if set(features.columns) != set(self.feature_columns):

            raise ValueError("Invalid feature schema")

        if len(features) == 0:

            raise ValueError("Empty input")

        prepared = features[self.feature_columns].copy()

        for column in self.numerical_columns:

            prepared[column] = prepared[column].replace(
                [np.inf, -np.inf],
                np.nan,
            )

        for column in self.categorical_columns:

            values = prepared[column].astype(object)

            prepared[column] = values.where(
                values.notna(),
                None,
            )

        return prepared

    def fit(self, features):

        prepared = self.prepare(features)

        self.transformer.fit(prepared)

        self.fitted = True

        return self

    def transform(self, features):

        if not self.fitted:

            raise RuntimeError("Preprocessor not fitted")

        prepared = self.prepare(features)

        transformed = self.transformer.transform(
            prepared
        )

        transformed = np.asarray(
            transformed,
            dtype=np.float32,
        )

        if not np.isfinite(transformed).all():

            raise ValueError("Nonfinite transformed features")

        return transformed

    def fit_transform(self, features):

        return self.fit(features).transform(features)

    def feature_names(self):

        if not self.fitted:

            raise RuntimeError("Preprocessor not fitted")

        return self.transformer.get_feature_names_out().tolist()
