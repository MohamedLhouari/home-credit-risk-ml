"""Compute descriptive statistics in DuckDB without materializing histories in Python."""

from typing import Any

import duckdb

from home_credit.validation.contracts import TABLES, column_type


def profile_table(
    db: duckdb.DuckDBPyConnection, name: str, expected: int
) -> dict[str, Any]:
    """Reconcile the Parquet count, require valid IDs and measure missingness."""
    columns = TABLES[name]
    metrics = ["count(*)"]
    for col in columns:
        metrics.append(f"count(*) - count({col})")
        if col.startswith("SK_ID_"):
            metrics.append(f"min({col})")
        elif column_type(col) == "DOUBLE":
            metrics.append(f"countif(NOT isfinite({col}))")
    values = iter(db.sql(f"SELECT {', '.join(metrics)} FROM {name}").fetchone())
    rows = next(values)
    if rows != expected:
        raise ValueError(f"{name}: written and read row counts differ")
    stats = {}
    for col in columns:
        missing = next(values)
        dtype = column_type(col)
        if col.startswith("SK_ID_"):
            minimum = next(values)
            if missing or minimum <= 0:
                raise ValueError(f"{name}.{col}: null or nonpositive ID")
        elif dtype == "DOUBLE" and next(values):
            raise ValueError(f"{name}.{col}: non-finite value")
        stats[col] = {"type": dtype, "missing": missing, "missing_rate": missing / rows}
    return {"rows": rows, "columns": stats}


def explore_training(db: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Describe only training outcomes. Never filter, fit or transform model inputs."""
    rows, positives, sentinel, unknown, bad_credit = db.sql("""
        SELECT count(*), count(*) FILTER (WHERE TARGET = 1),
               count(*) FILTER (WHERE DAYS_EMPLOYED = 365243),
               count(*) FILTER (WHERE CODE_GENDER = 'XNA'),
               count(*) FILTER (WHERE AMT_CREDIT <= 0)
        FROM application_train
    """).fetchone()
    distributions = {}
    for col in (
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "DAYS_BIRTH",
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
    ):
        quantiles = db.sql(f"""
            SELECT quantile_cont({col}, [0, 0.25, 0.5, 0.75, 0.99, 1])
            FROM application_train
        """).fetchone()[0]
        if quantiles is not None:
            distributions[col] = dict(
                zip(
                    ("min", "p25", "median", "p75", "p99", "max"),
                    quantiles,
                    strict=True,
                )
            )
    contracts = db.sql("""
        SELECT NAME_CONTRACT_TYPE, count(*), countif(TARGET = 1), avg(TARGET)
        FROM application_train GROUP BY 1 ORDER BY 2 DESC, 1
    """).fetchall()
    return {
        "positive": positives,
        "negative": rows - positives,
        "positive_rate": positives / rows,
        "days_employed_365243": sentinel,
        "gender_xna": unknown,
        "nonpositive_credit": bad_credit,
        "distributions": distributions,
        "by_contract": [
            {"contract": label, "rows": n, "positive": pos, "positive_rate": rate}
            for label, n, pos, rate in contracts
        ],
    }
