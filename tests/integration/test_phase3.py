"""Run the complete offline path from synthetic CSVs to applicant features."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from home_credit.config import Settings
from home_credit.phase2 import run as ingest
from home_credit.phase3 import run

from .synthetic import make_dataset, write_table


def populate_history(raw: Path) -> None:
    """Add boundary dates, missing parents, multiple loans and partial payments."""
    loan = {
        "SK_ID_CURR": 1,
        "SK_ID_BUREAU": 20,
        "DAYS_CREDIT": -200,
        "DAYS_CREDIT_UPDATE": -3,
        "AMT_CREDIT_SUM": 200,
        "AMT_CREDIT_SUM_DEBT": 50,
    }
    write_table(
        raw,
        "bureau",
        [
            loan,
            dict(loan, SK_ID_BUREAU=22, DAYS_CREDIT_UPDATE=1),
            dict(loan, SK_ID_BUREAU=23, DAYS_CREDIT=0),
            dict(loan, SK_ID_BUREAU=24, DAYS_CREDIT_UPDATE=None),
            dict(loan, SK_ID_BUREAU=25, DAYS_CREDIT=-100, AMT_CREDIT_SUM=0),
        ],
    )
    write_table(
        raw,
        "bureau_balance",
        [
            {"SK_ID_BUREAU": key, "MONTHS_BALANCE": month, "STATUS": status}
            for key, month, status in [
                (20, -1, "1"),
                (20, -2, "X"),
                (20, -3, "C"),
                (25, -1, "0"),
                (20, 0, "5"),
                (21, -4, "5"),
                (22, -5, "5"),
            ]
        ],
    )
    prev = {"SK_ID_CURR": 1, "SK_ID_PREV": 30}
    write_table(
        raw,
        "previous_application",
        [
            dict(
                prev,
                DAYS_DECISION=-120,
                NAME_CONTRACT_STATUS="Approved",
                AMT_CREDIT=80,
                AMT_APPLICATION=100,
            ),
            dict(
                prev, SK_ID_PREV=31, DAYS_DECISION=-15, NAME_CONTRACT_STATUS="Refused"
            ),
            dict(prev, SK_ID_PREV=32, DAYS_DECISION=0, NAME_CONTRACT_STATUS="Refused"),
        ],
    )
    due = dict(prev, DAYS_INSTALMENT=-10, AMT_PAYMENT=30)
    write_table(
        raw,
        "installments_payments",
        [
            dict(due, DAYS_ENTRY_PAYMENT=-11),
            dict(due, DAYS_ENTRY_PAYMENT=-8, AMT_PAYMENT=70),
            dict(due, DAYS_ENTRY_PAYMENT=0),
            dict(due, DAYS_ENTRY_PAYMENT=None),
            dict(due, DAYS_ENTRY_PAYMENT=-1, DAYS_INSTALMENT=1),
            dict(due, DAYS_ENTRY_PAYMENT=-1, SK_ID_PREV=32),
        ],
    )
    write_table(
        raw,
        "POS_CASH_balance",
        [
            dict(prev, SK_ID_PREV=99, MONTHS_BALANCE=-1, SK_DPD=3),
            dict(prev, MONTHS_BALANCE=0, SK_DPD=100),
        ],
    )
    write_table(
        raw,
        "credit_card_balance",
        [
            dict(
                prev,
                MONTHS_BALANCE=-1,
                SK_DPD=0,
                AMT_BALANCE=20,
                AMT_CREDIT_LIMIT_ACTUAL=100,
            ),
            dict(
                prev,
                MONTHS_BALANCE=-2,
                SK_DPD=1,
                AMT_BALANCE=40,
                AMT_CREDIT_LIMIT_ACTUAL=0,
            ),
            dict(prev, MONTHS_BALANCE=1, SK_DPD=30),
            dict(prev, SK_ID_CURR=7, SK_ID_PREV=90, MONTHS_BALANCE=-1, SK_DPD=5),
        ],
    )


class EndToEndFeatures(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.settings = Settings(root / "data", root / "artifacts", 42)
        self.output = self.settings.data_dir / "processed"
        make_dataset(self.settings.raw_dir)
        populate_history(self.settings.raw_dir)
        ingest(self.settings)

    def read_rows(self, stem: str) -> list[dict]:
        """Read a tiny, keyed fixture in a stable order."""
        with duckdb.connect() as db:
            relation = db.read_parquet(str(self.output / f"{stem}.parquet")).order(
                "SK_ID_CURR"
            )
            return [
                dict(zip(relation.columns, row, strict=True))
                for row in relation.fetchall()
            ]

    def test_features_grain_eligibility_and_schema(self) -> None:
        report = run(self.settings)
        manifest = self.settings.artifacts_dir / "reports" / "features.json"
        self.assertEqual(json.loads(manifest.read_text()), report)
        self.assertEqual(report["rows"], {"train": 6, "test": 2})
        self.assertEqual(len(report["history"]), 6)
        for block in report["history"].values():
            self.assertEqual(
                sum(item["events"] for item in block["joins"].values()),
                block["eligible_rows"],
            )
            for split, expected in report["rows"].items():
                stats = block["joins"][split]
                self.assertEqual(
                    (stats["before"], stats["after"]), (expected, expected)
                )
        first, second, *_ = self.read_rows("features_train")
        test = self.read_rows("features_test")
        self.assertEqual(list(first), ["SK_ID_CURR", *report["predictors"]])
        self.assertEqual(list(first), list(test[0]))
        self.assertTrue(
            {"TARGET", "SK_ID_PREV", "SK_ID_BUREAU", "CODE_GENDER"}.isdisjoint(first)
        )
        self.assertEqual(first["CREDIT_TO_INCOME"], 1.5)
        self.assertEqual(first["BUREAU_LOANS"], 2)
        self.assertEqual(first["BUREAU_MEAN_DEBT_RATIO"], 0.25)
        self.assertEqual(first["BB_SNAPSHOTS"], 4)
        self.assertEqual(first["BB_DELINQUENT_SHARE"], 0.5)
        self.assertEqual(first["BB_WORST_BUCKET"], 1)
        self.assertEqual(first["PREV_APPLICATIONS"], 2)
        self.assertEqual(first["PREV_REFUSAL_SHARE"], 0.5)
        self.assertAlmostEqual(first["PREV_MEAN_GRANTED_RATIO"], 0.8)
        self.assertEqual(first["PAY_RECORDS"], 2)
        self.assertEqual(first["PAY_LATE_SHARE"], 0.5)
        self.assertEqual(first["PAY_MAX_LATE_DAYS"], 2)
        self.assertEqual(first["PAY_MEAN_AMOUNT"], 50)
        self.assertEqual(first["POS_MAX_DPD"], 3)
        self.assertEqual(first["CARD_LATE_SHARE"], 0.5)
        self.assertAlmostEqual(first["CARD_MEAN_UTILIZATION"], 0.2)
        self.assertEqual(second["PAY_RECORDS"], 0)
        self.assertIsNone(second["PAY_LATE_SHARE"])
        self.assertEqual(test[0]["CARD_MAX_DPD"], 5)
        self.assertEqual(test[1]["CARD_SNAPSHOTS"], 0)

    def test_labels_and_other_applicants_cannot_affect_features(self) -> None:
        run(self.settings)
        original = self.read_rows("features_train")
        labels = self.read_rows("labels_train")
        test = self.read_rows("features_test")
        raw = self.settings.raw_dir
        write_table(
            raw,
            "application_train",
            [
                {
                    **row,
                    "TARGET": 1 - row["TARGET"],
                    "AMT_INCOME_TOTAL": 999
                    if i == 0
                    else original[i]["AMT_INCOME_TOTAL"],
                    "AMT_CREDIT": original[i]["AMT_CREDIT"],
                    "DAYS_EMPLOYED": 365243 if i == 0 else None,
                }
                for i, row in enumerate(labels)
            ],
        )
        ingest(self.settings)
        run(self.settings)
        updated = self.read_rows("features_train")
        self.assertNotEqual(updated[0], original[0])
        self.assertEqual(updated[1:], original[1:])
        self.assertEqual(self.read_rows("features_test"), test)
        self.assertEqual(
            [r["TARGET"] for r in self.read_rows("labels_train")],
            [1 - r["TARGET"] for r in labels],
        )

    def test_entirely_ineligible_block_has_zero_counts_and_null_rates(self) -> None:
        write_table(
            self.settings.raw_dir,
            "POS_CASH_balance",
            [{"SK_ID_CURR": 1, "SK_ID_PREV": 30, "MONTHS_BALANCE": 0, "SK_DPD": 100}],
        )
        ingest(self.settings)
        report = run(self.settings)
        self.assertEqual(report["history"]["POS_CASH_balance"]["eligible_rows"], 0)
        for row in self.read_rows("features_train"):
            self.assertEqual(row["POS_SNAPSHOTS"], 0)
            self.assertIsNone(row["POS_LATE_SHARE"])

    def test_history_for_unknown_applicant_cannot_disappear_silently(self) -> None:
        write_table(
            self.settings.raw_dir,
            "POS_CASH_balance",
            [{"SK_ID_CURR": 99, "SK_ID_PREV": 99, "MONTHS_BALANCE": -1}],
        )
        ingest(self.settings)
        with self.assertRaisesRegex(ValueError, "eligible history lost"):
            run(self.settings)

    def test_invalid_schema_does_not_replace_outputs(self) -> None:
        self.output.mkdir()
        previous = self.output / "features_train.parquet"
        previous.write_bytes(b"prior verified output")
        path = self.settings.data_dir / "interim" / "application_test.parquet"
        with duckdb.connect() as db:
            db.sql("SELECT 1 AS SK_ID_CURR, 1 AS TARGET").write_parquet(str(path))
        with self.assertRaisesRegex(ValueError, "application_test: unexpected"):
            run(self.settings)
        self.assertEqual(previous.read_bytes(), b"prior verified output")
