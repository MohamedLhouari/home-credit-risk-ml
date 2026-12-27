"""Focused applicant identity, ratio and predictor safety checks."""

import unittest

import duckdb

from home_credit.features.application import APPLICATION_SQL
from home_credit.features.validation import check_features, check_population


class FeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.db.execute(
            "CREATE TABLE application_train AS SELECT unnest([1, 2]) AS SK_ID_CURR"
        )

    def test_population_detects_same_size_substitution(self) -> None:
        self.db.execute("CREATE TABLE changed AS SELECT unnest([1, 3]) AS SK_ID_CURR")
        with self.assertRaisesRegex(ValueError, "IDs changed"):
            check_population(self.db, "changed", "train")

    def test_population_rejects_lost_null_and_multiplied_ids(self) -> None:
        for ids in ("[1]", "[1, NULL]", "[1, 1, 2]"):
            with self.subTest(ids=ids):
                self.db.execute(
                    f"CREATE OR REPLACE TABLE changed AS SELECT unnest({ids}) AS SK_ID_CURR"
                )
                with self.assertRaises(ValueError):
                    check_population(self.db, "changed", "train")

    def test_forbidden_predictors_and_nonfinite_results(self) -> None:
        for expression in (
            "1 AS TARGET",
            "1 AS SK_ID_PREV",
            "1/0 AS RATIO",
            "'NaN'::DOUBLE AS VALUE_X",
        ):
            with self.subTest(expression=expression):
                self.db.execute(
                    f"CREATE OR REPLACE TABLE bad AS SELECT 1 AS SK_ID_CURR, {expression}"
                )
                with self.assertRaises(ValueError):
                    check_features(self.db, "bad")

    def test_invalid_denominators_and_sentinels(self) -> None:
        self.db.execute("""
            CREATE TABLE application_test AS SELECT 9 AS SK_ID_CURR,
            'Cash' AS NAME_CONTRACT_TYPE, 0 AS AMT_INCOME_TOTAL, -1 AS AMT_CREDIT,
            1 AS AMT_ANNUITY, NULL::DOUBLE AS AMT_GOODS_PRICE,
            NULL AS EXT_SOURCE_1, 0.1 AS EXT_SOURCE_2, NULL AS EXT_SOURCE_3,
            0 AS AMT_REQ_CREDIT_BUREAU_MON, 0 AS AMT_REQ_CREDIT_BUREAU_YEAR,
            365243 AS DAYS_EMPLOYED, -30 AS DAYS_REGISTRATION, 1 AS DAYS_LAST_PHONE_CHANGE
        """)
        result = self.db.sql(APPLICATION_SQL.format(split="test"))
        row = dict(zip(result.columns, result.fetchone(), strict=True))
        for name in (
            "CREDIT_TO_INCOME",
            "ANNUITY_TO_INCOME",
            "ANNUITY_TO_CREDIT",
            "CREDIT_TO_GOODS",
            "EMPLOYMENT_DAYS",
            "PHONE_CHANGE_DAYS",
        ):
            self.assertIsNone(row[name])
        self.assertEqual(row["EMPLOYMENT_SENTINEL"], 1)
        self.assertEqual(row["EXT_MISSING_COUNT"], 2)
        self.assertEqual(row["REGISTRATION_DAYS"], 30)
