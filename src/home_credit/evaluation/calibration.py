"""Sigmoid calibration and exploratory threshold selection on development OOF scores."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline


def _log_odds(p: np.ndarray) -> np.ndarray:
    """Clip saturated scores solely for the logit transform."""
    if p.ndim != 1 or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Expected finite probabilities in [0, 1]")
    return logit(np.clip(p.astype(float), 1e-7, 1 - 1e-7)).reshape(-1, 1)


def f1_threshold(y: np.ndarray, probability: np.ndarray) -> float:
    """Choose the largest observed cutoff tied for maximum development F1."""
    precision, recall, thresholds = precision_recall_curve(y, probability)
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denom,
        out=np.zeros_like(denom),
        where=denom > 0,
    )
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


@dataclass
class CalibratedModel:
    """Fitted development pipeline, sigmoid and illustrative cutoff kept together."""

    pipeline: Pipeline
    sigmoid: LogisticRegression
    threshold: float

    def calibrate(self, p: np.ndarray) -> np.ndarray:
        """Map raw classifier probabilities to the positive class probability."""
        return self.sigmoid.predict_proba(_log_odds(p))[:, 1]

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        """Preserve the two-column convention of the underlying binary classifier."""
        p = self.calibrate(self.pipeline.predict_proba(x)[:, 1])
        return np.column_stack((1 - p, p))


def calibrate(
    pipeline: Pipeline, oof: np.ndarray, y_dev: np.ndarray
) -> CalibratedModel:
    """Fit on development predictions only. Never pass holdout labels here."""
    if oof.shape != y_dev.shape or set(np.unique(y_dev)) != {0, 1}:
        raise ValueError("Expected paired out-of-fold predictions and binary labels")
    sigmoid = LogisticRegression(C=1e6, tol=1e-9, max_iter=500)
    sigmoid.fit(_log_odds(oof), y_dev)
    fitted = CalibratedModel(pipeline, sigmoid, 0.5)
    fitted.threshold = f1_threshold(y_dev, fitted.calibrate(oof))
    return fitted
