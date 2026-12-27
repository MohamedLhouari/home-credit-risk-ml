"""Check application keys, auxiliary files and history relationships."""

import csv
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pandera.pandas as pa

from home_credit.validation.contracts import DICTIONARY


def validate_applications(frame: pd.DataFrame, *, labeled: bool) -> None:
    """Check all rows of the core projection, keeping nullable predictors for later."""
    columns = {
        "SK_ID_CURR": pa.Column(np.int64, pa.Check.gt(0), unique=True),
        "AMT_INCOME_TOTAL": pa.Column(float, pa.Check(np.isfinite), nullable=True),
        "AMT_CREDIT": pa.Column(float, pa.Check(np.isfinite), nullable=True),
    }
    if labeled:
        columns["TARGET"] = pa.Column(np.int8, pa.Check.isin([0, 1]))
    pa.DataFrameSchema(columns, strict=True).validate(frame)
    if labeled and frame["TARGET"].nunique() != 2:
        raise ValueError("Both TARGET classes must be represented")


def check_applications(db: duckdb.DuckDBPyConnection, raw: Path) -> dict[str, int]:
    """Verify train/test separation and auxiliary files without using template labels."""
    core = "SK_ID_CURR, AMT_INCOME_TOTAL, AMT_CREDIT"
    train = db.sql(f"SELECT {core}, TARGET FROM application_train").df()
    test = db.sql(f"SELECT {core} FROM application_test").df()
    validate_applications(train, labeled=True)
    validate_applications(test, labeled=False)
    if test.SK_ID_CURR.isin(train.SK_ID_CURR).any():
        raise ValueError("Overlapping train and test applicant IDs")

    template = pd.read_csv(
        raw / "sample_submission.csv", usecols=["SK_ID_CURR"], dtype="string"
    )["SK_ID_CURR"]
    if not template.str.fullmatch("[0-9]+").fillna(False).all():
        raise ValueError("Invalid sample submission ID")
    if not np.array_equal(np.sort(template.astype("int64")), np.sort(test.SK_ID_CURR)):
        raise ValueError("Submission IDs must match test IDs exactly")

    with (raw / f"{DICTIONARY}.csv").open(encoding="cp1252", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        next(reader)
        count = 0
        for record in reader:
            if len(record) != 5:
                raise ValueError("Malformed data dictionary")
            count += 1
        if not count:
            raise ValueError("Empty data dictionary")
    return {"sample_submission_rows": len(template), "dictionary_rows": count}


def check_history(db: duckdb.DuckDBPyConnection) -> dict[str, dict[str, int]]:
    """Require unique parent keys and report unmatched child rows without dropping any."""
    db.sql("""
        CREATE VIEW applicants AS
        SELECT SK_ID_CURR FROM application_train UNION ALL
        SELECT SK_ID_CURR FROM application_test
    """)
    for table, key in [
        ("bureau", "SK_ID_BUREAU"),
        ("previous_application", "SK_ID_PREV"),
    ]:
        if db.sql(f"SELECT count(*) != count(DISTINCT {key}) FROM {table}").fetchone()[
            0
        ]:
            raise ValueError(f"{table}: duplicate or null {key}")

    links = {
        "bureau": ("applicants", "SK_ID_CURR"),
        "previous_application": ("applicants", "SK_ID_CURR"),
        "bureau_balance": ("bureau", "SK_ID_BUREAU"),
        "POS_CASH_balance": ("previous_application", "SK_ID_PREV, SK_ID_CURR"),
        "credit_card_balance": ("previous_application", "SK_ID_PREV, SK_ID_CURR"),
        "installments_payments": ("previous_application", "SK_ID_PREV, SK_ID_CURR"),
    }
    results = {}
    for child, (parent, keys) in links.items():
        missing = db.sql(
            f"SELECT count(*) FROM {child} ANTI JOIN {parent} USING ({keys})"
        ).fetchone()[0]
        results[child] = {"unmatched_parent_rows": missing}
        if "SK_ID_CURR" in keys and parent != "applicants":
            conflicts = db.sql(f"""
                SELECT count(*) FROM {child} h
                JOIN previous_application p USING (SK_ID_PREV)
                WHERE h.SK_ID_CURR <> p.SK_ID_CURR
            """).fetchone()[0]
            if conflicts:
                raise ValueError(
                    f"{child}: {conflicts} rows with conflicting applicant IDs"
                )
            results[child]["conflicting_applicant_rows"] = conflicts
            results[child]["unmatched_applicant_rows"] = db.sql(
                f"SELECT count(*) FROM {child} ANTI JOIN applicants USING (SK_ID_CURR)"
            ).fetchone()[0]
    return results
