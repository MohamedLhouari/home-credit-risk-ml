"""Build complete, invented Home Credit CSV fixtures for offline integration tests."""

import csv
from pathlib import Path

from home_credit.validation.contracts import DICTIONARY, REFERENCE, TABLES

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic"


def write_table(raw: Path, name: str, rows: list[dict]) -> None:
    """Expand small fixtures to the full input header, leaving other columns null."""
    with (raw / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=(TABLES | REFERENCE)[name])
        writer.writeheader()
        writer.writerows(rows)


def make_dataset(raw: Path) -> None:
    """Include repeated history rows and one intentionally unmatched bureau record."""
    raw.mkdir(parents=True)
    for name in ("application_train", "application_test"):
        with (FIXTURES / f"{name}.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        rows[0]["DAYS_EMPLOYED"] = "365243"
        write_table(raw, name, rows)
    write_table(raw, DICTIONARY, [{"Table": "application_train", "Row": "TARGET"}])
    write_table(raw, "sample_submission", [{"SK_ID_CURR": 8}, {"SK_ID_CURR": 7}])
    write_table(raw, "bureau", [{"SK_ID_CURR": 1, "SK_ID_BUREAU": 20}])
    write_table(
        raw,
        "bureau_balance",
        [
            {"SK_ID_BUREAU": 20, "MONTHS_BALANCE": -1, "STATUS": "0"},
            {"SK_ID_BUREAU": 20, "MONTHS_BALANCE": -2, "STATUS": "C"},
            {"SK_ID_BUREAU": 21, "MONTHS_BALANCE": -1, "STATUS": "X"},
        ],
    )
    record = {"SK_ID_PREV": 30, "SK_ID_CURR": 1}
    for table in (
        "previous_application",
        "installments_payments",
        "POS_CASH_balance",
        "credit_card_balance",
    ):
        write_table(raw, table, [record])
