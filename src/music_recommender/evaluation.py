"""Offline evaluation for Surprise-compatible recommenders."""

from __future__ import annotations

from collections import defaultdict
from math import sqrt
from typing import Any, Iterable


def evaluate_ranking(
    model: Any,
    testset: Iterable[tuple[Any, Any, float]],
    *,
    k: int = 30,
    threshold: float = 1.5,
) -> dict[str, float]:
    """Calculate RMSE and macro-averaged precision, recall, and F1 at ``k``."""

    if k < 1:
        raise ValueError("k must be at least 1")

    predictions = list(model.test(list(testset)))
    if not predictions:
        raise ValueError("testset produced no predictions")

    by_user: dict[Any, list[tuple[float, float]]] = defaultdict(list)
    squared_errors = []
    for prediction in predictions:
        by_user[prediction.uid].append((float(prediction.est), float(prediction.r_ui)))
        squared_errors.append((float(prediction.est) - float(prediction.r_ui)) ** 2)

    precisions: list[float] = []
    recalls: list[float] = []
    for scores in by_user.values():
        scores.sort(key=lambda pair: pair[0], reverse=True)
        relevant = sum(actual >= threshold for _, actual in scores)
        recommended = sum(estimate >= threshold for estimate, _ in scores[:k])
        relevant_and_recommended = sum(
            estimate >= threshold and actual >= threshold for estimate, actual in scores[:k]
        )

        precisions.append(relevant_and_recommended / recommended if recommended else 0.0)
        recalls.append(relevant_and_recommended / relevant if relevant else 0.0)

    precision = sum(precisions) / len(precisions)
    recall = sum(recalls) / len(recalls)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    rmse = sqrt(sum(squared_errors) / len(squared_errors))

    return {
        "rmse": rmse,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "f1_at_k": f1,
    }
