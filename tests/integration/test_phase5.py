"""Run a small, isolated CPU search with local tracking and no Kaggle inputs."""

import json
import sqlite3
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import joblib
import numpy as np

from home_credit.config import load_settings
from home_credit.evaluation.metrics import scores
from home_credit.training.data import fixed_split, load_training
from home_credit.training.tuning import load_partition


class TuningWorkflow(unittest.TestCase):
    def test_search_tracking_calibration_and_shap(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / "config.toml"
            config.write_text(
                'data_dir="data"\nartifacts_dir="artifacts"\nrandom_seed=42\n'
                "[duckdb]\nthreads=1\n",
                encoding="utf-8",
            )
            settings = load_settings(config)
            data = settings.data_dir / "processed"
            reports = settings.artifacts_dir / "reports"
            data.mkdir(parents=True)
            reports.mkdir(parents=True)
            with duckdb.connect() as db:
                inputs = db.sql("""
                    SELECT i AS SK_ID_CURR, i % 23 AS AMOUNT,
                           CASE WHEN i % 3 = 0 THEN 'A' ELSE 'B' END AS NAME_CONTRACT_TYPE
                    FROM range(1,481) t(i)
                """)
                schema = dict(
                    zip(inputs.columns[1:], map(str, inputs.types[1:]), strict=True)
                )
                inputs.write_parquet(str(data / "features_train.parquet"))
                db.sql("""
                    SELECT i AS SK_ID_CURR, ((i % 23) + (i % 7) > 18)::TINYINT AS TARGET
                    FROM range(1,481) t(i) ORDER BY i DESC
                """).write_parquet(str(data / "labels_train.parquet"))
            (reports / "features.json").write_text(
                json.dumps({"rows": {"train": 480}, "predictors": schema}),
                encoding="utf-8",
            )
            with self.assertRaises(FileNotFoundError):
                load_partition(settings)
            x, y = load_training(settings)
            plan = fixed_split(
                y, 42, settings.artifacts_dir / "splits" / "phase4.parquet"
            )
            # A subprocess closes MLflow's pooled SQLite handles before Windows cleanup.
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-m",
                    "home_credit.phase5",
                    "--config",
                    str(config),
                    "--trials",
                    "2",
                ],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=300,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            result = json.loads((reports / "phase5.json").read_text(encoding="utf-8"))
            study = json.loads((reports / "search.json").read_text(encoding="utf-8"))
            self.assertEqual(study["development"], 384)
            self.assertEqual(result["holdout_rows"], 96)
            self.assertEqual(result["shap"]["sample_size"], 96)
            self.assertLess(result["shap"]["max_probability_error"], 1e-5)
            self.assertNotIn("SK_ID_CURR", result["shap"]["mean_absolute_shap"])
            self.assertIn(
                "TreeSHAP", (reports / "phase5.html").read_text(encoding="utf-8")
            )
            for name, info in result["models"].items():
                trials = study["studies"][name]["trials"]
                self.assertEqual(len(trials), 2)
                self.assertEqual(max(t["roc_auc"] for t in trials), info["cv_roc_auc"])
                fitted = joblib.load(
                    settings.artifacts_dir / "models" / "phase5" / f"{name}.joblib"
                )
                p = fitted.predict_proba(x.loc[plan == -1])
                np.testing.assert_allclose(p.sum(axis=1), 1)
                self.assertEqual(
                    scores(y.to_numpy()[plan == -1], p[:, 1], fitted.threshold),
                    info["adjusted"],
                )
            connection = sqlite3.connect(
                settings.artifacts_dir / "mlflow" / "tracking.db"
            )
            try:
                finished = connection.execute(
                    "SELECT count(*) FROM runs WHERE status = 'FINISHED'"
                ).fetchone()[0]
                self.assertEqual(finished, 5)
            finally:
                connection.close()
