
import time

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
)

from threadpoolctl import threadpool_limits

from cyberlytics.models.phishing.factory import (
    build_phishing_pipeline,
)


SEARCH_SPACES = {
    "logistic_regression": {
        "classifier__C": [0.01, 0.1, 1, 10],
    },
    "random_forest": {
        "classifier__n_estimators": [100, 150, 200],
        "classifier__max_depth": [10, 20, 30, None],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__max_features": ["sqrt", "log2", 0.5],
        "classifier__class_weight": [None, "balanced"],
    },
    "extra_trees": {
        "classifier__n_estimators": [100, 150, 200, 250],
        "classifier__max_depth": [10, 20, 30, None],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__max_features": ["sqrt", "log2", 0.5],
        "classifier__class_weight": [None, "balanced"],
    },
    "hist_gradient_boosting": {
        "classifier__max_iter": [100, 150, 200],
        "classifier__max_leaf_nodes": [15, 31, 63],
        "classifier__learning_rate": [0.05, 0.1, 0.15],
        "classifier__l2_regularization": [0, 0.1, 1],
    },
}


class PhishingOptimizer:

    def __init__(self, seed=42, threads=2):

        self.seed = seed
        self.threads = threads

    def optimize(
        self,
        model_name,
        features,
        labels,
        iterations=12,
        folds=3,
    ):

        if model_name not in SEARCH_SPACES:
            raise ValueError("Unsupported optimization model")

        if iterations < 1 or folds < 2:
            raise ValueError("Invalid search configuration")

        pipeline = build_phishing_pipeline(
            model_name,
            self.seed,
            self.threads,
        )

        cv = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=self.seed,
        )

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=SEARCH_SPACES[model_name],
            n_iter=iterations,
            scoring="f1_macro",
            cv=cv,
            n_jobs=1,
            random_state=self.seed,
            refit=True,
            error_score="raise",
            verbose=2,
        )

        started = time.perf_counter()

        with threadpool_limits(limits=self.threads):

            search.fit(features, labels)

        report = {
            "model": model_name,
            "best_parameters": search.best_params_,
            "best_cv_f1_macro": float(search.best_score_),
            "search_seconds": time.perf_counter() - started,
            "iterations": len(search.cv_results_["params"]),
            "folds": folds,
        }

        return search.best_estimator_, report
