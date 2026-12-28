
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler

from sklearn.dummy import DummyClassifier

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)


PHISHING_MODEL_NAMES = (
    "dummy",
    "logistic_regression",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
)


def build_phishing_pipeline(
    name,
    seed=42,
    threads=2,
):

    models = {
        "dummy": DummyClassifier(
            strategy="most_frequent",
        ),
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=20,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=threads,
            random_state=seed,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=150,
            max_depth=20,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=threads,
            random_state=seed,
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.1,
                max_leaf_nodes=31,
                early_stopping=True,
                random_state=seed,
            )
        ),
    }

    if name not in models:
        raise ValueError("Unsupported phishing model")

    preprocessor = (
        StandardScaler()
        if name == "logistic_regression"
        else "passthrough"
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", models[name]),
    ])
