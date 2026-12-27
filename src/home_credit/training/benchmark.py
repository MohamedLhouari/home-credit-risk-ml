"""Run paired stratified folds and a separate fixed holdout benchmark."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from home_credit.evaluation.metrics import reliability, scores
from home_credit.training.data import FOLDS, HOLDOUT
from home_credit.training.models import MODELS, make_model


def cross_validate(
    x: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    covered: np.ndarray,
    model: str,
    seed: int,
    threads: int,
) -> dict[str, Any]:
    """Fit fresh pipelines on development folds only. Retain aggregate diagnostics."""
    if set(np.unique(folds)) != set(range(FOLDS)):
        raise ValueError("Expected development folds only")
    oof = np.full(len(y), np.nan)
    results = []
    for fold in range(FOLDS):
        valid = folds == fold
        pipeline = make_model(model, list(x), seed, threads)
        pipeline.fit(x.loc[~valid], y[~valid])
        oof[valid] = pipeline.predict_proba(x.loc[valid])[:, 1]
        results.append(scores(y[valid], oof[valid]))
        print(f"  Fold {fold + 1} ROC-AUC {results[-1]['roc_auc']:.6f}", flush=True)

    frame = pd.DataFrame(results)
    groups = {}
    for group, mask in (("covered", covered), ("absent", ~covered)):
        if len(np.unique(y[mask])) == 2:
            groups[group] = {"n": int(mask.sum()), **scores(y[mask], oof[mask])}
    return {
        "folds": results,
        "mean": frame.mean().to_dict(),
        "std": frame.std().to_dict(),
        "oof": scores(y, oof),
        "coverage_oof": groups,
        "reliability": reliability(y, oof),
    }


def benchmark(
    x: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    seed: int,
    threads: int,
    stage: Path,
) -> dict[str, Any]:
    """Compare both predictor sets on identical folds before scoring any holdout."""
    dev = folds != HOLDOUT
    columns = list(x)
    reduced = [col for col in columns if not col.startswith("BB_")]
    coverage = x.loc[dev, "BB_SNAPSHOTS"].to_numpy() > 0
    cv = {}
    for variant, predictors in (("full", columns), ("without_bb", reduced)):
        matrix = x.loc[dev, predictors]
        cv[variant] = {}
        for name in MODELS:
            print(f"CV {variant} / {name}", flush=True)
            cv[variant][name] = cross_validate(
                matrix, y[dev], folds[dev], coverage, name, seed, threads
            )
        del matrix

    validation = {}
    for name in MODELS:
        pipeline = make_model(name, columns, seed, threads)
        pipeline.fit(x.loc[dev], y[dev])
        p = pipeline.predict_proba(x.loc[~dev])[:, 1].astype(float)
        validation[name] = {
            "scores": scores(y[~dev], p),
            "reliability": reliability(y[~dev], p),
        }
        print(f"Holdout {name} {validation[name]['scores']}", flush=True)
        joblib.dump(pipeline, stage / f"{name}.joblib", compress=3)
    return {"columns": columns, "cv": cv, "holdout": validation}
