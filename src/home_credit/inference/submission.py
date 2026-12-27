"""Score separate test features in chunks and publish a keyed Kaggle CSV."""

import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
from pydantic import ValidationError

from home_credit.config import Settings
from home_credit.features.validation import check_keys
from home_credit.inference.schema import Features
from home_credit.inference.scoring import COLUMNS, Predictor

HEADER = ["SK_ID_CURR", "TARGET"]


def template_ids(path: Path) -> list[int]:
    """Read only template keys. Placeholder outcomes are never used as labels."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != HEADER:
            raise ValueError("Invalid submission template header")
        keys = []
        for row in reader:
            if (
                len(row) != 2
                or not row[0].isascii()
                or not row[0].isdecimal()
                or int(row[0]) <= 0
            ):
                raise ValueError("Invalid submission template row")
            keys.append(int(row[0]))
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("Expected unique, nonempty template IDs")
    return keys


def score_test(
    settings: Settings, model: Predictor, chunk_size: int
) -> dict[int, float]:
    """Reject duplicate keys, overlap with training, extra columns and invalid test rows."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    folder = settings.data_dir / "processed"
    result = {}
    with duckdb.connect(
        config={"threads": settings.threads, "memory_limit": f"{settings.memory_mb}MB"}
    ) as db:
        test = db.read_parquet(str(folder / "features_test.parquet"))
        if test.columns != [HEADER[0], *COLUMNS] or str(test.types[0]) != "BIGINT":
            raise ValueError("Unexpected test schema")
        test.create_view("test_rows")
        db.read_parquet(str(folder / "features_train.parquet")).project(
            "SK_ID_CURR"
        ).create_view("training_ids")
        expected = check_keys(db, "test_rows")
        if db.sql(
            "SELECT 1 FROM test_rows JOIN training_ids USING (SK_ID_CURR) LIMIT 1"
        ).fetchone():
            raise ValueError("Overlapping train and test IDs")

        cursor = db.execute("SELECT * FROM test_rows")
        while rows := cursor.fetchmany(chunk_size):
            try:
                records = [
                    Features.model_validate(dict(zip(COLUMNS, row[1:], strict=True)))
                    for row in rows
                ]
            except ValidationError:
                raise ValueError(
                    f"Invalid test features in chunk starting at row {len(result)}"
                ) from None
            probabilities = model.predict(records)
            result.update(
                (row[0], float(p)) for row, p in zip(rows, probabilities, strict=True)
            )
    if len(result) != expected:
        raise ValueError("Test count changed during scoring")
    return result


def write_submission(path: Path, keys: list[int], predictions: dict[int, float]) -> str:
    """Verify every serialized prediction and atomically replace the previous CSV."""
    if not keys or len(keys) != len(predictions) or set(keys) != predictions.keys():
        raise ValueError("Submission and test ID sets differ")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        with staged.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows((key, predictions[key]) for key in keys)
        with staged.open(newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream)
            if next(reader) != HEADER:
                raise ValueError("Invalid submission header")
            for key, row in zip(keys, reader, strict=True):
                value = float(row[1])
                if (
                    row[0] != str(key)
                    or not 0 <= value <= 1
                    or value != predictions[key]
                ):
                    raise ValueError("Submission failed round-trip validation")
        with staged.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        staged.replace(path)
    return digest


def generate(
    settings: Settings, model: Predictor, chunk_size: int
) -> dict[str, str | int | float]:
    """Generate an ordered local file and return aggregate diagnostics only."""
    keys = template_ids(settings.raw_dir / "sample_submission.csv")
    predictions = score_test(settings, model, chunk_size)
    path = settings.artifacts_dir / "predictions" / "submission.csv"
    digest = write_submission(path, keys, predictions)
    values = np.array([predictions[key] for key in keys])
    return {
        "model": model.family,
        "model_sha256": model.model_id,
        "probability": "raw",
        "rows": len(keys),
        "min": float(values.min()),
        "mean": float(values.mean()),
        "max": float(values.max()),
        "submission_sha256": digest,
    }
