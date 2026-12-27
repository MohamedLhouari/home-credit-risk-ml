"""Seeded Optuna searches on Phase 4 development folds only."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from home_credit.config import Settings, load_settings
from home_credit.evaluation.metrics import scores
from home_credit.training.data import FOLDS, HOLDOUT, fixed_split, load_training
from home_credit.training.models import make_model

Params = dict[str, int | float]
BASELINES: dict[str, Params] = {
    "lightgbm": {
        "n_estimators": 100,
        "learning_rate": 0.08,
        "num_leaves": 31,
        "min_child_samples": 50,
        "reg_lambda": 0.0,
    },
    "xgboost": {
        "n_estimators": 100,
        "learning_rate": 0.08,
        "max_depth": 5,
        "min_child_weight": 1,
        "reg_lambda": 1.0,
    },
}


def load_partition(settings: Settings) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Verify the saved benchmark split before any search or calibration."""
    path = settings.artifacts_dir / "splits" / "phase4.parquet"
    if not path.is_file():
        raise FileNotFoundError("Run Phase 4 to establish the benchmark split first")
    x, y = load_training(settings)
    return x, y.to_numpy(), fixed_split(y, settings.random_seed, path)


def candidate(
    name: str, params: Params, columns: list[str], settings: Settings
) -> Pipeline:
    """Reuse the Phase 4 preprocessing and fixed CPU settings."""
    if set(params) != set(BASELINES[name]):
        raise ValueError(f"Unexpected parameters for {name}")
    pipe = make_model(name, columns, settings.random_seed, min(settings.threads, 2))
    pipe.set_params(**{f"classifier__{key}": value for key, value in params.items()})
    return pipe


def fold_predictions(
    name: str,
    params: Params,
    x: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    settings: Settings,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Generate one prediction per development row from a model that excluded it."""
    if (
        set(np.unique(folds)) != set(range(FOLDS))
        or len(x) != len(y)
        or len(y) != len(folds)
    ):
        raise ValueError("Expected aligned development folds only")
    oof = np.full(len(y), np.nan)
    results = []
    for fold in range(FOLDS):
        valid = folds == fold
        model = candidate(name, params, list(x), settings)
        model.fit(x.loc[~valid], y[~valid])
        oof[valid] = model.predict_proba(x.loc[valid])[:, 1]
        results.append(scores(y[valid], oof[valid]))
    return oof, results


def suggest(trial: optuna.Trial, name: str) -> Params:
    """Bound the number and complexity of trees for CPU-only training."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 220, step=40),
        "learning_rate": trial.suggest_float("learning_rate", 0.035, 0.1, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 8.0),
    }
    if name == "lightgbm":
        params["num_leaves"] = trial.suggest_int("num_leaves", 16, 48)
        params["min_child_samples"] = trial.suggest_int("min_child_samples", 30, 180)
    else:
        params["max_depth"] = trial.suggest_int("max_depth", 3, 6)
        params["min_child_weight"] = trial.suggest_int("min_child_weight", 1, 25)
    return params


def search(
    name: str,
    x: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    settings: Settings,
    trials: int,
) -> dict[str, Any]:
    """Include the original configuration as trial zero in each paired study."""
    if trials < 1:
        raise ValueError("At least one trial is required")
    sampler = optuna.samplers.TPESampler(seed=settings.random_seed, n_startup_trials=2)
    study = optuna.create_study(direction="maximize", sampler=sampler, study_name=name)
    study.enqueue_trial(BASELINES[name])

    def objective(trial: optuna.Trial) -> float:
        _, metrics = fold_predictions(name, suggest(trial, name), x, y, folds, settings)
        trial.set_user_attr("folds", metrics)
        return float(np.mean([m["roc_auc"] for m in metrics]))

    study.optimize(objective, n_trials=trials, n_jobs=1)
    return {
        "best": study.best_trial.number,
        "trials": [
            {
                "number": t.number,
                "params": t.params,
                "roc_auc": t.value,
                "folds": t.user_attrs["folds"],
            }
            for t in study.trials
        ],
    }


def tune(settings: Settings, trials: int = 4) -> dict[str, Any]:
    """Write an aggregate checkpoint so evaluation can run without repeating the search."""
    x, y, folds = load_partition(settings)
    dev = folds != HOLDOUT
    data = x.loc[dev], y[dev], folds[dev]
    result = {
        "seed": settings.random_seed,
        "columns": list(x),
        "development": int(dev.sum()),
        "studies": {},
    }
    with threadpool_limits(limits=min(2, settings.threads)):
        for name in BASELINES:
            result["studies"][name] = search(name, *data, settings, trials)
    path = settings.artifacts_dir / "reports" / "search.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(path)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.toml"))
    parser.add_argument("--trials", type=int, default=4)
    args = parser.parse_args()
    tune(load_settings(args.config), args.trials)
