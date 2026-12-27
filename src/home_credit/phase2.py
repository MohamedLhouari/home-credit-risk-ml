"""Run the Phase 2 data audit from a local configuration file."""

import argparse
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import duckdb

from home_credit.config import Settings, load_settings
from home_credit.ingestion.parquet import convert_table
from home_credit.profiling.analysis import explore_training, profile_table
from home_credit.profiling.report import render_report
from home_credit.validation.contracts import TABLES, check_headers
from home_credit.validation.integrity import check_applications, check_history


def run(settings: Settings) -> dict[str, Any]:
    """Stage outputs locally and publish only after all blocking checks pass."""
    raw = settings.raw_dir
    check_headers(raw)
    interim = settings.data_dir / "interim"
    reports = settings.artifacts_dir / "reports"
    interim.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    tables = {}
    with TemporaryDirectory(dir=interim) as directory:
        folder = Path(directory)
        options = {
            "threads": settings.threads,
            "memory_limit": f"{settings.memory_mb}MB",
            "temp_directory": str(folder / "spill"),
            "max_temp_directory_size": "256MB",
            "preserve_insertion_order": False,
        }
        with duckdb.connect(config=options) as db:
            for name in TABLES:
                count = convert_table(db, raw, folder, name)
                profile = profile_table(db, name, count)
                profile["csv_bytes"] = (raw / f"{name}.csv").stat().st_size
                profile["parquet_bytes"] = (folder / f"{name}.parquet").stat().st_size
                tables[name] = profile
                logging.info(
                    "%s: %s rows, %d columns",
                    name,
                    f"{count:,}",
                    len(profile["columns"]),
                )
                if name == "application_test":
                    references = check_applications(db, raw)
            report = {
                "tables": tables,
                "reference": references,
                "relationships": check_history(db),
                "training": explore_training(db),
            }
        payload = json.dumps(report, indent=2, allow_nan=False)
        with TemporaryDirectory(dir=reports) as staged:
            summary = Path(staged) / "quality.json"
            summary.write_text(payload + "\n", encoding="utf-8")
            html = Path(staged) / "eda.html"
            html.write_text(render_report(report), encoding="utf-8")
            for name in TABLES:
                (folder / f"{name}.parquet").replace(interim / f"{name}.parquet")
            html.replace(reports / html.name)
            summary.replace(reports / summary.name)
    return report


def main() -> None:
    """Expose a repeatable command for local use."""
    parser = argparse.ArgumentParser(description=__doc__)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser.add_argument("--config", type=Path, default=Path("configs/default.toml"))
    settings = load_settings(parser.parse_args().config)
    report = run(settings)
    print(f"Training positive rate: {report['training']['positive_rate']:.4%}")
    print(f"Reports: {settings.artifacts_dir / 'reports'}")


if __name__ == "__main__":
    main()
