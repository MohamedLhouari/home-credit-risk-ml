"""Stream CSV columns into explicitly typed Parquet files."""

from pathlib import Path
from shutil import disk_usage

import duckdb

from home_credit.validation.contracts import TABLES, column_type


def convert_table(
    db: duckdb.DuckDBPyConnection, raw: Path, folder: Path, name: str
) -> int:
    """Return written rows. Strict integer parsing prevents lossy key/target rounding."""
    source = raw / f"{name}.csv"
    dest = folder / f"{name}.parquet"
    if disk_usage(folder).free < source.stat().st_size + 512 * 1024**2:
        raise OSError(f"{name}: low disk space for staging. Free space and retry.")

    fields = {}
    projections = []
    for col in TABLES[name]:
        dtype = column_type(col)
        if dtype in {"BIGINT", "INTEGER", "TINYINT"}:
            fields[col] = "VARCHAR"
            pattern = "[01]" if col == "TARGET" else "-?[0-9]+"
            projections.append(
                f"CASE WHEN {col} IS NULL THEN NULL "
                f"WHEN regexp_full_match({col}, '{pattern}') THEN CAST({col} AS {dtype}) "
                f"ELSE error('Invalid integer: {name}.{col}') END AS {col}"
            )
        else:
            fields[col] = dtype
            projections.append(col)

    # All identifiers and SQL types come from the fixed schema, never the input header.
    query = f"""
        COPY (
            SELECT {", ".join(projections)}
            FROM read_csv(?, header=true, auto_detect=false, delim=',',
                          columns={fields}, strict_mode=true, ignore_errors=false)
        ) TO '{dest.as_posix().replace("'", "''")}' (FORMAT parquet, COMPRESSION zstd)
    """
    count = db.execute(query, [str(source)]).fetchone()[0]
    if not count:
        raise ValueError(f"{name}: empty table")
    db.read_parquet(str(dest)).create_view(name)
    return count
