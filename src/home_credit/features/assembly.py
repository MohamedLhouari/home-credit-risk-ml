"""Materialize and validate each applicant-level join before proceeding."""

from typing import Any

import duckdb

from home_credit.features.application import APPLICATION_SQL
from home_credit.features.history import HISTORIES, History, prepare_history
from home_credit.features.validation import SPLITS, check_keys, check_population


def join_block(
    db: duckdb.DuckDBPyConnection, split: str, block: History
) -> dict[str, int]:
    """Join one validated aggregate. Only event counts have a structural zero."""
    current = f"features_{split}"
    before = check_population(db, current, split)
    count = block.count_column
    db.execute(f"""
        CREATE TEMP TABLE joined AS
        SELECT a.*, h.* EXCLUDE (SK_ID_CURR, {count}), coalesce(h.{count}, 0) AS {count}
        FROM {current} a LEFT JOIN history_block h USING (SK_ID_CURR)
    """)
    after = check_population(db, "joined", split)
    covered, events = db.sql(
        f"SELECT count(*) FILTER (WHERE {count} > 0), sum({count}) FROM joined"
    ).fetchone()
    db.execute(f"DROP TABLE {current}")
    db.execute(f"ALTER TABLE joined RENAME TO {current}")
    return {"before": before, "after": after, "covered": covered, "events": events}


def assemble(db: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Keep only one aggregate and the two working populations between steps."""
    for split in SPLITS:
        db.execute(
            f"CREATE TEMP TABLE features_{split} AS "
            + APPLICATION_SQL.format(split=split)
        )
    prepare_history(db)
    audit = {}
    for block in HISTORIES:
        db.execute("CREATE TEMP TABLE history_block AS " + block.query)
        applicants = check_keys(db, "history_block")
        total = db.sql(f"SELECT count(*) FROM {block.source}").fetchone()[0]
        used = db.sql(
            f"SELECT coalesce(sum({block.count_column}), 0) FROM history_block"
        ).fetchone()[0]
        if used > total:
            raise ValueError(f"{block.source}: duplicated history records")
        joins = {split: join_block(db, split, block) for split in SPLITS}
        if (
            sum(j["covered"] for j in joins.values()) != applicants
            or sum(j["events"] for j in joins.values()) != used
        ):
            raise ValueError(f"{block.source}: eligible history lost during joins")
        audit[block.source] = {
            "input_rows": total,
            "eligible_rows": used,
            "excluded_rows": total - used,
            "joins": joins,
        }
        db.execute("DROP TABLE history_block")
    return audit
