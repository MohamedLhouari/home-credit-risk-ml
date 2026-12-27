"""Exercise all four models and both feature variants without Kaggle files."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import joblib
import numpy as np

from home_credit.config import Settings
from home_credit.evaluation.metrics import scores
from home_credit.phase4 import run
from home_credit.training.data import fixed_split, load_training
from home_credit.training.models import MODELS


class BenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.settings = Settings(root / "data", root / "artifacts", 42, threads=1)
        self.data = self.settings.data_dir / "processed"
        self.data.mkdir(parents=True)
        self.reports = self.settings.artifacts_dir / "reports"
        self.reports.mkdir(parents=True)
        with duckdb.connect() as db:
            features = db.sql("""
                SELECT i AS SK_ID_CURR,
                       CASE WHEN i % 2 = 0 THEN 'Cash' ELSE 'Revolving' END AS NAME_CONTRACT_TYPE,
                       CASE WHEN i % 13 <> 0 THEN i % 17 END AS AMOUNT,
                       i % 3 AS BB_SNAPSHOTS, i % 4 AS BB_RECENCY_MONTHS,
                       i % 5 AS BB_WORST_BUCKET, (i % 7)/7 AS BB_DELINQUENT_SHARE
                FROM range(1,241) t(i)
            """)
            predictors = dict(
                zip(features.columns[1:], map(str, features.types[1:]), strict=True)
            )
            features.write_parquet(str(self.data / "features_train.parquet"))
            db.sql("""
                SELECT i AS SK_ID_CURR, (i % 11 < 3)::TINYINT AS TARGET
                FROM range(1,241) t(i) ORDER BY i DESC
            """).write_parquet(str(self.data / "labels_train.parquet"))
        (self.reports / "features.json").write_text(
            json.dumps({"rows": {"train": 240}, "predictors": predictors}),
            encoding="utf-8",
        )

    def test_full_workflow_and_reloaded_models(self) -> None:
        with redirect_stdout(StringIO()):
            result = run(self.settings)
        self.assertEqual(
            json.loads((self.reports / "benchmark.json").read_text()), result
        )
        html = (self.reports / "benchmark.html").read_text(encoding="utf-8")
        self.assertEqual(html.count("<svg"), 4)
        x, y = load_training(self.settings)
        self.assertNotIn("SK_ID_CURR", x)
        np.testing.assert_array_equal(y.to_numpy(), y.index.to_numpy() % 11 < 3)
        splits = fixed_split(
            y, 42, self.settings.artifacts_dir / "splits" / "phase4.parquet"
        )
        valid = splits == -1
        self.assertEqual(int(valid.sum()), 48)
        for variant in ("full", "without_bb"):
            for name in MODELS:
                entry = result["cv"][variant][name]
                self.assertEqual(len(entry["folds"]), 3)
                self.assertEqual(sum(b["count"] for b in entry["reliability"]), 192)
        for name in MODELS:
            model = joblib.load(
                self.settings.artifacts_dir / "models" / "phase4" / f"{name}.joblib"
            )
            p = model.predict_proba(x.loc[valid])[:, 1].astype(float)
            self.assertEqual(
                scores(y.to_numpy()[valid], p), result["holdout"][name]["scores"]
            )
            if name == "dummy":
                np.testing.assert_allclose(p, y.loc[~valid].mean())

    def test_replaced_id_is_rejected(self) -> None:
        with duckdb.connect() as db:
            db.sql(
                "SELECT i AS SK_ID_CURR, i % 2 AS TARGET FROM range(2,242) t(i)"
            ).write_parquet(str(self.data / "labels_train.parquet"))
        with self.assertRaisesRegex(ValueError, "IDs differ"):
            load_training(self.settings)
