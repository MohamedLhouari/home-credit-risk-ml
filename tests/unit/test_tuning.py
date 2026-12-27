"""Check threshold selection, calibration and boundaries of the search."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from home_credit.config import Settings
from home_credit.evaluation.calibration import calibrate, f1_threshold
from home_credit.evaluation.metrics import scores
from home_credit.training.tuning import BASELINES, fold_predictions


class TuningTests(unittest.TestCase):
    def test_threshold_maximizes_f1_including_tied_probabilities(self) -> None:
        y = np.array([0, 0, 1, 0, 1, 1, 0])
        p = np.array([0.01, 0.02, 0.1, 0.1, 0.2, 0.3, 0.4])
        cutoff = f1_threshold(y, p)
        best = max((f1_score(y, p >= value), value) for value in np.unique(p))
        self.assertAlmostEqual(cutoff, best[1])
        self.assertAlmostEqual(scores(y, p, cutoff)["f1"], best[0])
        self.assertEqual(scores(y, p, cutoff)["roc_auc"], scores(y, p)["roc_auc"])

    def test_sigmoid_handles_endpoints_and_preserves_order_on_positive_signal(
        self,
    ) -> None:
        y = np.array([0, 0, 1, 0, 1, 1])
        p = np.array([0.0, 0.1, 0.25, 0.6, 0.65, 1.0])
        fitted = calibrate(Pipeline([]), p, y)
        calibrated = fitted.calibrate(p)
        self.assertTrue(np.all(np.diff(calibrated) > 0))
        self.assertTrue(np.all((0 <= calibrated) & (calibrated <= 1)))
        self.assertEqual(fitted.threshold, f1_threshold(y, calibrated))

    def test_invalid_oof_or_cutoff(self) -> None:
        y = np.array([0, 1])
        for bad in (np.nan, -1.0, 1.1):
            with self.assertRaises(ValueError):
                calibrate(Pipeline([]), np.array([0.3, bad]), y)
            with self.assertRaises(ValueError):
                scores(y, np.array([0.2, 0.6]), bad)

    def test_holdout_is_rejected_by_fold_fitting(self) -> None:
        with self.assertRaisesRegex(ValueError, "development folds only"):
            fold_predictions(
                "lightgbm",
                BASELINES["lightgbm"],
                pd.DataFrame({"x": range(4)}),
                np.array([0, 1, 0, 1]),
                np.array([-1, 0, 1, 2]),
                Settings(Path("data"), Path("artifacts"), 42),
            )
