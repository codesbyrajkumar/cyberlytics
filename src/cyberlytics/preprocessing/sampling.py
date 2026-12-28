
import numpy as np
import polars as pl

from sklearn.model_selection import train_test_split


class StratifiedSampler:

    def __init__(self, seed=42):

        self.seed = seed

    def sample(
        self,
        frame,
        target="attack_cat",
        max_samples=50000,
    ):

        if max_samples <= 0:
            raise ValueError(
                "max_samples must be positive"
            )

        if frame.height <= max_samples:
            return frame.clone()

        indices = np.arange(frame.height)

        selected, _ = train_test_split(
            indices,
            train_size=max_samples,
            random_state=self.seed,
            stratify=frame[target].to_numpy(),
        )

        return frame[selected.tolist()]

    def split(
        self,
        frame,
        target="attack_cat",
        validation_size=0.2,
    ):

        indices = np.arange(frame.height)

        train_indices, val_indices = train_test_split(
            indices,
            test_size=validation_size,
            random_state=self.seed,
            stratify=frame[target].to_numpy(),
        )

        return (
            frame[train_indices.tolist()],
            frame[val_indices.tolist()],
        )

    def distribution(self, frame, target):

        return (
            frame.group_by(target)
            .agg(pl.len().alias("records"))
            .with_columns(
                (
                    pl.col("records")
                    / pl.col("records").sum()
                    * 100
                ).round(4).alias("percentage")
            )
            .sort(target)
        )
