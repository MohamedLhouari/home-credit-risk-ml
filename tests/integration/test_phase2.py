"""Exercise the real ingestion code using only invented rows in temporary folders."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandera.pandas as pa

from home_credit.config import Settings
from home_credit.phase2 import run

from .synthetic import make_dataset, write_table


class AuditTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.settings = Settings(root / "data", root / "artifacts", 42)
        self.raw = self.settings.raw_dir
        self.interim = root / "data" / "interim"
        self.reports = root / "artifacts" / "reports"
        make_dataset(self.raw)

    def test_round_trip_and_repeated_run(self) -> None:
        report = run(self.settings)
        self.assertEqual(len(list(self.interim.glob("*.parquet"))), 8)
        self.assertEqual(
            json.loads((self.reports / "quality.json").read_text()), report
        )
        html = (self.reports / "eda.html").read_text(encoding="utf-8")
        self.assertIn("33.33% positive", html)
        self.assertEqual(html.count("<details>"), 8)
        self.assertEqual(report["training"]["positive_rate"], 2 / 6)
        self.assertEqual(report["training"]["gender_xna"], 0)
        self.assertEqual(report["training"]["days_employed_365243"], 1)
        self.assertEqual(
            report["relationships"]["bureau_balance"]["unmatched_parent_rows"], 1
        )
        train = report["tables"]["application_train"]
        self.assertEqual(train["columns"]["DAYS_EMPLOYED"]["missing"], 5)
        with duckdb.connect() as db:
            test = db.read_parquet(str(self.interim / "application_test.parquet"))
            self.assertNotIn("TARGET", test.columns)
            self.assertEqual(test.count("*").fetchone()[0], 2)
        self.assertEqual(run(self.settings)["training"], report["training"])

    def test_no_test_target_even_if_empty(self) -> None:
        path = self.raw / "application_test.csv"
        path.write_text("SK_ID_CURR,TARGET\n7,\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "application_test: header mismatch"):
            run(self.settings)

    def test_train_test_overlap(self) -> None:
        write_table(self.raw, "application_test", [{"SK_ID_CURR": 1}])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            run(self.settings)

    def test_duplicate_application(self) -> None:
        write_table(self.raw, "application_test", [{"SK_ID_CURR": 7}] * 2)
        with self.assertRaises(pa.errors.SchemaError):
            run(self.settings)

    def test_invalid_integer_tokens_are_never_rounded(self) -> None:
        for key, value in [("TARGET", "0.5"), ("TARGET", "2"), ("SK_ID_CURR", "1.1")]:
            with self.subTest(key=key, value=value):
                row = {"SK_ID_CURR": "1", "TARGET": "1"}
                row[key] = value
                write_table(self.raw, "application_train", [row])
                with self.assertRaisesRegex(duckdb.Error, "Invalid integer"):
                    run(self.settings)

    def test_submission_is_a_set_match(self) -> None:
        write_table(self.raw, "sample_submission", [{"SK_ID_CURR": 7}] * 2)
        with self.assertRaisesRegex(ValueError, "Submission IDs"):
            run(self.settings)

    def test_conflicting_applicant_on_existing_loan(self) -> None:
        write_table(self.raw, "POS_CASH_balance", [{"SK_ID_PREV": 30, "SK_ID_CURR": 2}])
        with self.assertRaisesRegex(ValueError, "conflicting applicant"):
            run(self.settings)

    def test_failed_validation_preserves_existing_outputs(self) -> None:
        self.interim.mkdir()
        existing = self.interim / "application_train.parquet"
        existing.write_bytes(b"previous run")
        write_table(self.raw, "bureau", [{"SK_ID_BUREAU": 10, "SK_ID_CURR": 1}] * 2)
        with self.assertRaisesRegex(ValueError, "duplicate or null"):
            run(self.settings)
        self.assertEqual(existing.read_bytes(), b"previous run")
        self.assertFalse((self.reports / "quality.json").exists())
