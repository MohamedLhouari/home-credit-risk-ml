"""Build the same invented two-row model and inputs for HTTP and Compose tests."""

import argparse
import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from home_credit.config import Settings
from home_credit.evaluation.calibration import calibrate
from home_credit.inference.scoring import COLUMNS, NUMERIC
from home_credit.phase6 import run
from home_credit.training.models import make_model


class ServingFixture:
    """Create an isolated two-class tree bundle without any private data."""

    def __init__(self, root: Path) -> None:
        self.settings = Settings(root / "data", root / "artifacts", 42, threads=1)
        self.data = self.settings.data_dir / "processed"
        self.data.mkdir(parents=True)
        self.settings.raw_dir.mkdir()
        (self.settings.raw_dir / "sample_submission.csv").write_text(
            "SK_ID_CURR,TARGET\n72,0.5\n71,0.5\n", encoding="utf-8"
        )
        self.submission = self.settings.artifacts_dir / "predictions" / "submission.csv"
        example = Path(__file__).resolve().parents[2] / "examples" / "application.json"
        first = json.loads(example.read_text(encoding="utf-8"))
        second = first | {"NAME_CONTRACT_TYPE": "Revolving loans", "EXT_SOURCE_2": 0.1}
        self.records = [first, second]
        self.matrix = pd.DataFrame(self.records, columns=COLUMNS)
        self.test = self.matrix.copy()
        self.test.insert(0, "SK_ID_CURR", np.array([71, 72], dtype=np.int64))
        self.write_test(self.test)
        with duckdb.connect() as db:
            db.sql("SELECT 1::BIGINT AS SK_ID_CURR").write_parquet(
                str(self.data / "features_train.parquet")
            )

        model = make_model("lightgbm", list(COLUMNS), 42, 1)
        model.set_params(classifier__n_estimators=5, classifier__min_child_samples=2)
        x = self.matrix.astype(NUMERIC)
        model.fit(pd.concat([x] * 20, ignore_index=True), [0, 1] * 20)
        self.expected = model.predict_proba(x)[:, 1].tolist()
        bundle = calibrate(
            model, np.array([0.2, 0.4, 0.6, 0.8]), np.array([0, 1, 0, 1])
        )
        models = self.settings.artifacts_dir / "models" / "phase5"
        models.mkdir(parents=True)
        joblib.dump(bundle, models / "lightgbm.joblib")
        self.report = self.settings.artifacts_dir / "reports" / "phase5.json"
        self.report.parent.mkdir()
        self.report.write_text(
            json.dumps(
                {
                    "winner": "lightgbm",
                    "models": {
                        "lightgbm": {
                            "params": {"n_estimators": 5, "min_child_samples": 2}
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

    def write_test(self, frame: pd.DataFrame) -> None:
        with duckdb.connect() as db:
            db.from_df(frame).write_parquet(str(self.data / "features_test.parquet"))


def export(root: Path) -> None:
    """Refuse to replace an existing directory or any trained artifacts."""
    root.mkdir()
    fixture = ServingFixture(root)
    run(fixture.settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    export(parser.parse_args().destination)
