"""Training helpers for the selected collaborative models."""

from __future__ import annotations

from typing import Any

import pandas as pd


def split_interactions(
    interactions: pd.DataFrame,
    *,
    test_size: float = 0.4,
    random_state: int = 42,
) -> tuple[Any, list[tuple[Any, Any, float]]]:
    """Create a Surprise trainset and testset from interaction data."""

    from surprise import Dataset, Reader
    from surprise.model_selection import train_test_split

    required = {"user_id", "song_id", "play_count"}
    missing = required.difference(interactions.columns)
    if missing:
        raise ValueError(f"interactions is missing columns: {', '.join(sorted(missing))}")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    reader = Reader(rating_scale=(0, 5))
    dataset = Dataset.load_from_df(
        interactions.loc[:, ["user_id", "song_id", "play_count"]],
        reader,
    )
    return train_test_split(dataset, test_size=test_size, random_state=random_state)


def fit_user_knn(trainset: Any) -> Any:
    """Fit the best ranking model from the recorded experiment."""

    from surprise import KNNBasic

    model = KNNBasic(
        k=40,
        min_k=9,
        sim_options={
            "name": "pearson_baseline",
            "user_based": True,
            "min_support": 2,
        },
        verbose=False,
    )
    return model.fit(trainset)


def fit_svd(trainset: Any) -> Any:
    """Fit the lowest-RMSE model from the recorded experiment."""

    from surprise import SVD

    model = SVD(
        n_epochs=30,
        lr_all=0.01,
        reg_all=0.2,
        random_state=1,
    )
    return model.fit(trainset)
