
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

from cyberlytics.ingestion.unsw_nb15 import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
)


def build_preprocessor(
    scale_numerical=True,
    sparse_output=True,
):

    numerical_steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True,
            ),
        ),
    ]

    if scale_numerical:

        numerical_steps.append(
            (
                "scaler",
                StandardScaler(),
            )
        )

    numerical_pipeline = Pipeline(
        numerical_steps
    )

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
                sparse_output=sparse_output,
            ),
        ),
    ])

    return ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                list(NUMERICAL_FEATURES),
            ),
            (
                "categorical",
                categorical_pipeline,
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
        sparse_threshold=(
            1.0 if sparse_output else 0.0
        ),
    )
