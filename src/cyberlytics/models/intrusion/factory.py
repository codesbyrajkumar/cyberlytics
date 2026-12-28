
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from cyberlytics.models.intrusion.preprocessor import (
    build_preprocessor,
)


MODEL_NAMES = (
    "dummy",
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
    "mlp",
)


def build_model(name, seed=42, threads=2):

    if name == "dummy":

        return DummyClassifier(
            strategy="most_frequent",
        )

    if name == "logistic_regression":

        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )

    if name == "decision_tree":

        return DecisionTreeClassifier(
            max_depth=15,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=seed,
        )

    if name == "random_forest":

        return RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=threads,
        )

    if name == "extra_trees":

        return ExtraTreesClassifier(
            n_estimators=100,
            max_depth=20,
            class_weight="balanced",
            random_state=seed,
            n_jobs=threads,
        )

    if name == "hist_gradient_boosting":

        return HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=31,
            learning_rate=0.1,
            random_state=seed,
        )

    if name == "mlp":

        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=50,
            early_stopping=True,
            batch_size=128,
            random_state=seed,
        )

    raise ValueError(
        f"Unsupported model: {name}"
    )


def build_pipeline(name, seed=42, threads=2):

    scale = name in {
        "logistic_regression",
        "mlp",
    }

    sparse = name != "hist_gradient_boosting"

    return Pipeline([
        (
            "preprocessor",
            build_preprocessor(
                scale_numerical=scale,
                sparse_output=sparse,
            ),
        ),
        (
            "classifier",
            build_model(
                name,
                seed=seed,
                threads=threads,
            ),
        ),
    ])
