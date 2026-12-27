"""Check data-quality rules independently of real or synthetic files."""

import unittest

import duckdb
import pandas as pd
import pandera.pandas as pa

from home_credit.profiling.analysis import profile_table
from home_credit.validation.integrity import validate_applications


class ValidationTests(unittest.TestCase):
    def test_null_or_invalid_history_key(self) -> None:
        with duckdb.connect() as db:
            for value in ("NULL", "0", "-1"):
                db.sql(
                    f"CREATE OR REPLACE VIEW bureau_balance AS SELECT "
                    f"{value} AS SK_ID_BUREAU, -2 AS MONTHS_BALANCE, 'C' AS STATUS"
                )
                with self.assertRaisesRegex(ValueError, "nonpositive ID"):
                    profile_table(db, "bureau_balance", 1)

    def test_application_label_domain_and_nullability(self) -> None:
        frame = pd.DataFrame(
            {
                "SK_ID_CURR": [1, 2],
                "AMT_INCOME_TOTAL": [100.0, 110.0],
                "AMT_CREDIT": [15.0, 20.0],
            }
        )
        for values in ([1, 2], [1, None]):
            with self.subTest(values=values):
                frame["TARGET"] = pd.Series(values, dtype="Int8")
                with self.assertRaises(pa.errors.SchemaError):
                    validate_applications(frame, labeled=True)

    def test_single_class(self) -> None:
        frame = pd.DataFrame(
            {
                "SK_ID_CURR": [1],
                "AMT_INCOME_TOTAL": [100.0],
                "AMT_CREDIT": [50.0],
                "TARGET": pd.Series([1], dtype="int8"),
            }
        )
        with self.assertRaisesRegex(ValueError, "Both TARGET classes"):
            validate_applications(frame, labeled=True)
