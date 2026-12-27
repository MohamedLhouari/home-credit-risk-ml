"""Consistent binary metrics for every model and partition."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

THRESHOLD = 0.5


def scores(
    y: np.ndarray, probability: np.ndarray, threshold: float = THRESHOLD
) -> dict[str, float]:
    """Use non-interpolated average precision as the precision-recall area."""
    if set(np.unique(y)) != {0, 1} or y.shape != probability.shape:
        raise ValueError("Metrics require paired binary labels with both classes")
    if not np.all((probability >= 0) & (probability <= 1)):
        raise ValueError("Expected finite probabilities in [0, 1]")
    if not 0 <= threshold <= 1:
        raise ValueError("Expected a threshold in [0, 1]")
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, probability >= threshold, average="binary", zero_division=0
    )
    return {
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc_ap": float(average_precision_score(y, probability)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "brier": float(brier_score_loss(y, probability)),
    }


def reliability(y: np.ndarray, probability: np.ndarray) -> list[dict[str, float]]:
    """Summarize nonempty, equal-width probability bins, including the endpoint 1."""
    bins = np.minimum((probability * 10).astype(int), 9)
    result = []
    for index in np.unique(bins):
        selected = bins == index
        result.append(
            {
                "bin": int(index),
                "count": int(selected.sum()),
                "predicted": float(probability[selected].mean()),
                "observed": float(y[selected].mean()),
            }
        )
    return result
