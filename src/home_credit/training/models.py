"""CPU baselines with all data-dependent transforms inside sklearn pipelines."""

from importlib.metadata import version

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from xgboost import __version__ as xgboost_version

MODELS = ("dummy", "logistic", "lightgbm", "xgboost")
CATEGORY = "NAME_CONTRACT_TYPE"


def package_version(name: str) -> str:
    """Report the imported XGBoost version for either standard or CPU wheels."""
    return xgboost_version if name == "xgboost" else version(name)


def make_model(name: str, columns: list[str], seed: int, threads: int) -> Pipeline:
    """Construct an unfitted estimator for one fold without viewing its validation set."""
    if any(c.upper().startswith(("SK_ID_", "TARGET")) for c in columns):
        raise ValueError("IDs and labels cannot be predictors")
    if name == "dummy":
        return Pipeline([("classifier", DummyClassifier(strategy="prior"))])
    numeric = [c for c in columns if c != CATEGORY]
    numbers = "passthrough"
    if name == "logistic":
        numbers = make_pipeline(
            SimpleImputer(
                strategy="median", keep_empty_features=True, add_indicator=True
            ),
            StandardScaler(),
        )
        estimator = LogisticRegression(solver="lbfgs", max_iter=500, random_state=seed)
    elif name == "lightgbm":
        estimator = LGBMClassifier(
            n_estimators=100,
            learning_rate=0.08,
            num_leaves=31,
            min_child_samples=50,
            deterministic=True,
            force_col_wise=True,
            n_jobs=threads,
            random_state=seed,
            verbosity=-1,
        )
    elif name == "xgboost":
        estimator = XGBClassifier(
            n_estimators=100,
            learning_rate=0.08,
            max_depth=5,
            tree_method="hist",
            device="cpu",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=threads,
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    encoder = OneHotEncoder(
        handle_unknown="ignore", sparse_output=False, dtype=np.float32
    )
    prep = ColumnTransformer(
        [("numeric", numbers, numeric), ("contract", encoder, [CATEGORY])]
    )
    if name == "lightgbm":
        prep.set_output(transform="pandas")
    return Pipeline([("preprocess", prep), ("classifier", estimator)])
