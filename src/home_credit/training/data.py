"""Load only labeled Phase 3 data and preserve keyed, stratified partitions."""

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from home_credit.config import Settings
from home_credit.features.validation import check_features, check_keys

KEY = "SK_ID_CURR"
HOLDOUT = -1
FOLDS = 3
HOLDOUT_FRACTION = 0.20


def load_training(settings: Settings) -> tuple[pd.DataFrame, pd.Series]:
    """Align predictors and labels by key. IDs stay in the index, outside the model."""
    folder = settings.data_dir / "processed"
    manifest = settings.artifacts_dir / "reports" / "features.json"
    contract = json.loads(manifest.read_text(encoding="utf-8"))
    with duckdb.connect(
        config={"threads": settings.threads, "memory_limit": f"{settings.memory_mb}MB"}
    ) as db:
        db.read_parquet(str(folder / "features_train.parquet")).create_view("inputs")
        db.read_parquet(str(folder / "labels_train.parquet")).create_view("labels")
        n = check_keys(db, "inputs")
        if not n or n != contract["rows"]["train"] or n != check_keys(db, "labels"):
            raise ValueError("Invalid training population size")
        if db.table("labels").columns != [KEY, "TARGET"]:
            raise ValueError("Unexpected label schema")
        schema = check_features(db, "inputs")
        if list(schema.items()) != list(contract["predictors"].items()):
            raise ValueError("Predictor schema does not match the Phase 3 manifest")
        if db.sql(
            "SELECT 1 FROM inputs ANTI JOIN labels USING (SK_ID_CURR) LIMIT 1"
        ).fetchone():
            raise ValueError("Training feature and label IDs differ")
        frame = (
            db.sql("""
            SELECT * FROM inputs JOIN labels USING (SK_ID_CURR) ORDER BY SK_ID_CURR
        """)
            .df()
            .set_index(KEY)
        )
    y = frame.pop("TARGET")
    if set(y.unique()) != {0, 1}:
        raise ValueError("Both binary classes and no null labels are required")
    numeric = [col for col, dtype in schema.items() if dtype != "VARCHAR"]
    return frame.astype(dict.fromkeys(numeric, "float32")), y.astype("int8")


def split_assignments(y: pd.Series, seed: int) -> pd.DataFrame:
    """Assign one held-out fold per development ID. Reserve -1 for final validation."""
    if not y.index.is_unique or y.index.hasnans or set(y.unique()) != {0, 1}:
        raise ValueError("Unique IDs and two binary classes are required")
    y = y.sort_index()
    dev, holdout = train_test_split(
        y, test_size=HOLDOUT_FRACTION, stratify=y, random_state=seed
    )
    if holdout.nunique() != 2 or dev.value_counts().min() < FOLDS or dev.nunique() != 2:
        raise ValueError("Too few samples for stratified holdout and folds")
    assignment = pd.Series(HOLDOUT, index=y.index, dtype="int8", name="fold")
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    for fold, (_, valid) in enumerate(splitter.split(dev.index, dev)):
        assignment.loc[dev.index[valid]] = fold
    return pd.DataFrame({KEY: y.index, "fold": assignment.to_numpy()})


def fixed_split(y: pd.Series, seed: int, path: Path) -> np.ndarray:
    """Refuse to silently change a saved benchmark when IDs or assignments drift."""
    plan = split_assignments(y, seed)
    with duckdb.connect() as db:
        if path.exists():
            saved = db.read_parquet(str(path)).order(KEY).df()
            if not saved.equals(plan):
                raise ValueError(
                    "Saved split differs. Review data and seed before starting a new benchmark."
                )
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            db.from_df(plan).write_parquet(str(temp), compression="zstd")
            temp.replace(path)
    return plan.set_index(KEY).loc[y.index, "fold"].to_numpy()
