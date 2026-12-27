"""Check stratification, fold-local preprocessing and probability metrics."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from home_credit.evaluation.metrics import reliability, scores
from home_credit.training.data import fixed_split, split_assignments
from home_credit.training.models import make_model


class SplitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.y = pd.Series([0, 0, 0, 1] * 60, index=np.arange(1, 241))

    def test_stratified_and_independent_of_row_order(self) -> None:
        plan = split_assignments(self.y, 42)
        shuffled = split_assignments(self.y.sample(frac=1, random_state=8), 42)
        pd.testing.assert_frame_equal(plan, shuffled)
        self.assertEqual(len(plan), plan.SK_ID_CURR.nunique())
        self.assertEqual(
            plan.fold.value_counts().to_dict(), {-1: 48, 0: 64, 1: 64, 2: 64}
        )
        for _, group in plan.groupby("fold"):
            self.assertEqual(self.y.loc[group.SK_ID_CURR].mean(), 0.25)

    def test_saved_partitions_cannot_silently_change(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "splits.parquet"
            original = fixed_split(self.y, 42, path)
            np.testing.assert_array_equal(
                fixed_split(self.y[::-1], 42, path), original[::-1]
            )
            with self.assertRaisesRegex(ValueError, "Saved split differs"):
                fixed_split(self.y, 43, path)

    def test_invalid_ids_and_labels(self) -> None:
        for bad in (pd.concat([self.y, self.y]), self.y * 0, self.y * 2):
            with self.assertRaises(ValueError):
                split_assignments(bad, 42)


class PipelineTests(unittest.TestCase):
    def test_validation_cannot_change_training_median_or_vocabulary(self) -> None:
        x = pd.DataFrame(
            {
                "AMOUNT": [1.0, 3.0, 5.0, np.nan],
                "NAME_CONTRACT_TYPE": ["A", "B", "A", "B"],
            }
        )
        model = make_model("logistic", list(x), 42, 1)
        model.fit(x, [0, 1, 0, 1])
        new = pd.DataFrame({"AMOUNT": [1e9], "NAME_CONTRACT_TYPE": ["never_seen"]})
        self.assertTrue(np.isfinite(model.predict_proba(new)).all())
        fitted = model.named_steps["preprocess"].named_transformers_
        self.assertEqual(
            fitted["numeric"].named_steps["simpleimputer"].statistics_[0], 3.0
        )
        self.assertEqual(list(fitted["contract"].categories_[0]), ["A", "B"])

    def test_identifiers_and_labels_rejected(self) -> None:
        for col in ("SK_ID_CURR", "SK_ID_PREV", "TARGET"):
            with self.assertRaisesRegex(ValueError, "predictors"):
                make_model("dummy", [col], 42, 1)


class MetricTests(unittest.TestCase):
    def test_prior_baseline_and_zero_division(self) -> None:
        values = scores(np.array([0, 0, 0, 1]), np.full(4, 0.25))
        self.assertEqual(
            values,
            {
                "roc_auc": 0.5,
                "pr_auc_ap": 0.25,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "brier": 0.1875,
            },
        )

    def test_reliability_includes_probability_one(self) -> None:
        bins = reliability(np.array([0, 0, 1, 1]), np.array([0.0, 0.01, 0.9, 1.0]))
        self.assertEqual([b["count"] for b in bins], [2, 2])
        self.assertEqual([b["observed"] for b in bins], [0.0, 1.0])

    def test_invalid_scores_fail(self) -> None:
        for value in (np.nan, 1.01, -0.01):
            with self.assertRaises(ValueError):
                scores(np.array([0, 1]), np.array([value, 0.5]))
