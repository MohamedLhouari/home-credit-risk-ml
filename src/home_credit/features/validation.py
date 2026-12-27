"""Check source contracts, applicant identity and the final predictor schema."""

from pathlib import Path

import duckdb

from home_credit.validation.contracts import TABLES, column_type

SPLITS = ("train", "test")


def check_keys(db: duckdb.DuckDBPyConnection, table: str) -> int:
    """Require unique positive IDs, allowing a history block to be empty."""
    rows, distinct, minimum = db.sql(f"""
        SELECT count(*), count(DISTINCT SK_ID_CURR), min(SK_ID_CURR) FROM {table}
    """).fetchone()
    if rows != distinct or (rows and minimum <= 0):
        raise ValueError(f"{table}: duplicate, null or invalid applicant ID")
    return rows


def check_population(db: duckdb.DuckDBPyConnection, table: str, split: str) -> int:
    """Prove set equality from uniqueness, equal counts and no missing source key."""
    source = f"application_{split}"
    expected = check_keys(db, source)
    actual = check_keys(db, table)
    if not expected or actual != expected:
        raise ValueError(f"{table}: expected {expected} applicants, found {actual}")
    if db.sql(f"""
        SELECT 1 FROM {source} ANTI JOIN {table} USING (SK_ID_CURR) LIMIT 1
    """).fetchone():
        raise ValueError(f"{table}: applicant IDs changed")
    return actual


def register_sources(db: duckdb.DuckDBPyConnection, folder: Path) -> None:
    """Read only Phase 2 outputs and fail closed on schema drift or invalid labels."""
    for name, columns in TABLES.items():
        path = folder / f"{name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run home_credit.phase2 first.")
        relation = db.read_parquet(str(path))
        if relation.columns != columns or [str(t) for t in relation.types] != [
            column_type(c) for c in columns
        ]:
            raise ValueError(f"{name}: unexpected Phase 2 schema")
        relation.create_view(name)
    for split in SPLITS:
        if not check_keys(db, f"application_{split}"):
            raise ValueError(f"Empty {split} population")
    if db.sql("""
        SELECT 1 FROM application_train JOIN application_test USING (SK_ID_CURR) LIMIT 1
    """).fetchone():
        raise ValueError("Overlapping train and test IDs")
    if db.sql("""
        SELECT 1 FROM application_train WHERE TARGET IS NULL OR TARGET NOT IN (0, 1) LIMIT 1
    """).fetchone():
        raise ValueError("Invalid training label")


def check_features(db: duckdb.DuckDBPyConnection, table: str) -> dict[str, str]:
    """Return predictor types separately from the key and reject nonfinite values."""
    relation = db.table(table)
    schema = dict(zip(relation.columns, map(str, relation.types), strict=True))
    del schema["SK_ID_CURR"]
    invalid = [c for c in schema if c.upper().startswith(("SK_ID_", "TARGET"))]
    if invalid:
        raise ValueError(f"Forbidden predictors: {invalid}")
    terms = [
        f"NOT isfinite({c})" for c, t in schema.items() if t in ("DOUBLE", "FLOAT")
    ]
    if (
        terms
        and db.sql(
            f"SELECT 1 FROM {table} WHERE {' OR '.join(terms)} LIMIT 1"
        ).fetchone()
    ):
        raise ValueError(f"{table}: nonfinite predictor")
    return schema
