from collections.abc import Mapping

import numpy as np
import pandas as pd

from sklearn.metrics import f1_score, log_loss


EMBER_GROUPS = {
    "byte_histogram": (0, 256),
    "byte_entropy": (256, 512),
    "strings": (512, 616),
    "general": (616, 626),
    "header": (626, 688),
    "sections": (688, 943),
    "imports": (943, 2223),
    "exports": (2223, 2351),
    "data_directories": (2351, 2381),
}


def take_rows(X, indices):
    if isinstance(X, pd.DataFrame):
        return X.iloc[indices].copy()

    return np.asarray(X)[indices].copy()


def feature_groups(X, ember=False):
    if ember:
        if X.shape[1] != 2381:
            raise ValueError("Invalid EMBER feature count")

        return {
            name: list(range(start, end))
            for name, (start, end) in EMBER_GROUPS.items()
        }

    names = (
        list(map(str, X.columns))
        if isinstance(X, pd.DataFrame)
        else [f"feature_{i}" for i in range(X.shape[1])]
    )

    return {
        name: [i]
        for i, name in enumerate(names)
    }
