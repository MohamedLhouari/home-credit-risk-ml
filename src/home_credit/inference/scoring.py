"""Load the verified Phase 5 winner and score through its original preprocessing."""

import hashlib
import json
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from home_credit.config import Settings
from home_credit.explainability.trees import explain
from home_credit.inference.schema import Features
from home_credit.training.models import CATEGORY

COLUMNS = tuple(Features.model_fields)
NUMERIC = {name: "float32" for name in COLUMNS if name != CATEGORY}


def _frame(records: list[Features]) -> pd.DataFrame:
    """Preserve the training column order and precision on every inference path."""
    return pd.DataFrame.from_records(
        [record.model_dump() for record in records], columns=COLUMNS
    ).astype(NUMERIC)


@dataclass
class Predictor:
    """One fitted model per process. Serialize concurrent CPU calls on small laptops."""

    family: str
    model_id: str
    pipeline: Pipeline
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def predict(self, records: list[Features]) -> np.ndarray:
        """Return P(TARGET=1) before sigmoid calibration, preserving input order."""
        if not records:
            raise ValueError("Empty prediction batch")
        frame = _frame(records)
        with self._lock:
            probabilities = self.pipeline.predict_proba(frame)[:, 1].astype(float)
        if probabilities.shape != (len(records),) or not np.all(
            (0 <= probabilities) & (probabilities <= 1)
        ):
            raise RuntimeError("Invalid model probability output")
        return probabilities

    def explain(self, record: Features) -> dict[str, Any]:
        """Explain exactly one row. The sampling seed has no effect on a singleton."""
        with self._lock:
            return explain(
                self.pipeline, _frame([record]), seed=0, limit=1, native=True
            )["example"]


def load_predictor(settings: Settings) -> Predictor:
    """Only deserialize trusted local artifacts selected by the Phase 5 CV report."""
    root = settings.artifacts_dir
    report = json.loads((root / "reports" / "phase5.json").read_text(encoding="utf-8"))
    family = report["winner"]
    if family not in ("lightgbm", "xgboost"):
        raise ValueError("Unsupported Phase 5 winner")
    path = root / "models" / "phase5" / f"{family}.joblib"
    with path.open("rb") as stream:
        model_id = hashlib.file_digest(stream, "sha256").hexdigest()
    pipeline = joblib.load(path).pipeline
    if tuple(pipeline.feature_names_in_) != COLUMNS or list(pipeline.classes_) != [
        0,
        1,
    ]:
        raise ValueError("Incompatible model features or class labels")
    estimator = pipeline.named_steps["classifier"]
    params = estimator.get_params()
    if estimator.__class__.__module__.split(".")[0] != family or any(
        params.get(key) != value
        for key, value in report["models"][family]["params"].items()
    ):
        raise ValueError("Model disagrees with Phase 5 report")
    return Predictor(family, model_id, pipeline)
