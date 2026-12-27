"""Build leakage-aware applicant features from the Phase 2 Parquet tables."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import duckdb

from home_credit.config import Settings, load_settings
from home_credit.features.assembly import assemble
from home_credit.features.validation import (
    SPLITS,
    check_features,
    check_population,
    register_sources,
)
from home_credit.validation.integrity import check_history


def export(db: duckdb.DuckDBPyConnection, stage: Path) -> dict[str, Any]:
    """Write keyed feature matrices and a separate target file. Recheck persisted data."""
    schemas = {}
    rows = {}
    for split in SPLITS:
        table = f"features_{split}"
        path = stage / f"{table}.parquet"
        db.sql(f"SELECT * FROM {table} ORDER BY SK_ID_CURR").write_parquet(
            str(path), compression="zstd"
        )
        saved = f"saved_{split}"
        db.read_parquet(str(path)).create_view(saved)
        rows[split] = check_population(db, saved, split)
        schemas[split] = check_features(db, saved)
    if list(schemas["train"].items()) != list(schemas["test"].items()):
        raise ValueError("Train and test predictor schemas differ")

    labels = stage / "labels_train.parquet"
    db.sql(
        "SELECT SK_ID_CURR, TARGET FROM application_train ORDER BY SK_ID_CURR"
    ).write_parquet(str(labels), compression="zstd")
    db.read_parquet(str(labels)).create_view("saved_labels")
    check_population(db, "saved_labels", "train")
    if db.sql("""
        SELECT 1 FROM saved_labels l JOIN application_train a USING (SK_ID_CURR)
        WHERE l.TARGET IS DISTINCT FROM a.TARGET LIMIT 1
    """).fetchone():
        raise ValueError("Labels changed during export")
    return {"rows": rows, "key": "SK_ID_CURR", "predictors": schemas["train"]}


def run(settings: Settings) -> dict[str, Any]:
    """Validate all inputs and outputs before replacing existing local results."""
    output = settings.data_dir / "processed"
    reports = settings.artifacts_dir / "reports"
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=output) as temp,
        TemporaryDirectory(dir=reports) as report_temp,
    ):
        stage = Path(temp)
        options = {
            "threads": settings.threads,
            "memory_limit": f"{settings.memory_mb}MB",
            "temp_directory": str(stage / "spill"),
            "max_temp_directory_size": "384MB",
            "preserve_insertion_order": False,
        }
        with duckdb.connect(config=options) as db:
            register_sources(db, settings.data_dir / "interim")
            relationships = check_history(db)
            history = assemble(db)
            report = export(db, stage)
            report.update(history=history, relationships=relationships)
        manifest = Path(report_temp) / "features.json"
        manifest.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for file in stage.glob("*.parquet"):
            file.replace(output / file.name)
        manifest.replace(reports / manifest.name)
    return report


def main() -> None:
    """Build both splits without fitting any learned transformations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.toml"))
    settings = load_settings(parser.parse_args().config)
    report = run(settings)
    for name, block in report["history"].items():
        print(
            f"{name}: {block['eligible_rows']:,} eligible, {block['excluded_rows']:,} excluded"
        )
    print(f"Applicants: {report['rows']}, predictors: {len(report['predictors'])}")
    print(f"Report: {settings.artifacts_dir / 'reports' / 'features.json'}")


if __name__ == "__main__":
    main()
