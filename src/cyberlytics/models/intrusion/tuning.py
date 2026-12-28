
import time

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
)

from threadpoolctl import threadpool_limits

from cyberlytics.models.intrusion.factory import (
    build_pipeline,
)


SEARCH_SPACES = {
    "logistic_regression": {
        "classifier__C": [
            0.01, 0.1, 1.0, 10.0, 100.0
        ],
        "classifier__class_weight": [
            None, "balanced"
        ],
    },
    "decision_tree": {
        "classifier__max_depth": [
            5, 10, 15, 20, 25
        ],
        "classifier__min_samples_leaf": [
            1, 2, 5, 10
        ],
    },
    "random_forest": {
        "classifier__n_estimators": [
            50, 100, 150
        ],
        "classifier__max_depth": [
            10, 15, 20, None
        ],
        "classifier__min_samples_leaf": [
            1, 2, 5
        ],
    },
    "extra_trees": {
        "classifier__n_estimators": [
            50, 100, 150
        ],
        "classifier__max_depth": [
            10, 15, 20, None
        ],
        "classifier__min_samples_leaf": [
            1, 2, 5
        ],
    },
    "hist_gradient_boosting": {
        "classifier__max_iter": [
            50, 100, 150
        ],
        "classifier__learning_rate": [
            0.03, 0.05, 0.1
        ],
        "classifier__max_leaf_nodes": [
            15, 31, 63
        ],
    },
    "mlp": {
        "classifier__hidden_layer_sizes": [
            (32,), (64,), (64, 32)
        ],
        "classifier__alpha": [
            0.0001, 0.001, 0.01
        ],
        "classifier__learning_rate_init": [
            0.0005, 0.001
        ],
    },
}


class HyperparameterOptimizer:

    def __init__(self, seed=42, threads=2):

        self.seed = seed
        self.threads = threads

    def optimize(
        self,
        model_name,
        features,
        labels,
        iterations=6,
        folds=3,
    ):

        if model_name not in SEARCH_SPACES:
            raise ValueError("Model cannot be optimized")

        if iterations < 1 or folds < 2:
            raise ValueError("Invalid search settings")

        pipeline = build_pipeline(
            model_name,
            seed=self.seed,
            threads=self.threads,
        )

        if model_name == "mlp":
            pipeline.set_params(
                classifier__early_stopping=False,
                classifier__max_iter=100,
            )

        cv = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=self.seed,
        )

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=SEARCH_SPACES[
                model_name
            ],
            n_iter=iterations,
            scoring="f1_macro",
            cv=cv,
            random_state=self.seed,
            n_jobs=1,
            refit=True,
            error_score="raise",
            return_train_score=False,
        )

        started = time.perf_counter()

        with threadpool_limits(
            limits=self.threads
        ):

            search.fit(features, labels)

        elapsed = time.perf_counter() - started

        report = {
            "model": model_name,
            "best_parameters": search.best_params_,
            "best_cv_f1_macro": float(
                search.best_score_
            ),
            "search_seconds": elapsed,
            "iterations": iterations,
            "folds": folds,
        }

        return search.best_estimator_, report
