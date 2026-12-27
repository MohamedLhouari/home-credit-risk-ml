"""Tune, calibrate, compare, explain and track the two tree families locally."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from home_credit.config import Settings, load_settings
from home_credit.evaluation.calibration import calibrate
from home_credit.evaluation.metrics import reliability, scores
from home_credit.evaluation.phase5_report import render
from home_credit.explainability.trees import explain
from home_credit.tracking.local import log_experiment
from home_credit.training.data import HOLDOUT
from home_credit.training.models import package_version
from home_credit.training.tuning import (
    BASELINES,
    candidate,
    fold_predictions,
    load_partition,
    tune,
)


def evaluate(settings: Settings, search: dict[str, Any], stage: Path) -> dict[str, Any]:
    """Choose configurations by CV, then assess all prespecified variants on the holdout."""
    x, y, folds = load_partition(settings)
    dev = folds != HOLDOUT
    if (
        search["seed"] != settings.random_seed
        or search["columns"] != list(x)
        or search["development"] != int(dev.sum())
        or set(search["studies"]) != set(BASELINES)
    ):
        raise ValueError("Incompatible search checkpoint")
    best = {}
    for family, study in search["studies"].items():
        selected = max(study["trials"], key=lambda trial: trial["roc_auc"])
        if selected["number"] != study["best"]:
            raise ValueError("Inconsistent search ranking")
        best[family] = selected
    winner = max(best, key=lambda name: best[name]["roc_auc"])
    result = {
        "winner": winner,
        "holdout_rows": int((~dev).sum()),
        "models": {},
        "versions": {
            p: package_version(p)
            for p in (
                "scikit-learn",
                "lightgbm",
                "xgboost",
                "optuna",
                "shap",
                "mlflow-skinny",
            )
        },
    }
    fitted = {}
    for name, trial in best.items():
        print(
            f"Replaying {name} trial {trial['number']} on development only", flush=True
        )
        params = trial["params"]
        oof, metrics = fold_predictions(
            name, params, x.loc[dev], y[dev], folds[dev], settings
        )
        for actual, expected in zip(metrics, trial["folds"], strict=True):
            for key, value in actual.items():
                if not np.isclose(value, expected[key], rtol=0, atol=1e-8):
                    raise ValueError("CV replay differs from checkpoint. Rerun search.")
        pipeline = candidate(name, params, list(x), settings)
        pipeline.fit(x.loc[dev], y[dev])
        fitted[name] = calibrate(pipeline, oof, y[dev])
        joblib.dump(fitted[name], stage / f"{name}.joblib", compress=3)

    # All choices, including both cutoffs, are frozen before scoring validation rows.
    validation = x.loc[~dev]
    truth = y[~dev]
    for name, model in fitted.items():
        raw = model.pipeline.predict_proba(validation)[:, 1].astype(float)
        calibrated = model.calibrate(raw)
        tn, fp, fn, tp = confusion_matrix(truth, calibrated >= model.threshold).ravel()
        result["models"][name] = {
            "trial": best[name]["number"],
            "cv_roc_auc": best[name]["roc_auc"],
            "baseline_cv_roc_auc": search["studies"][name]["trials"][0]["roc_auc"],
            "params": best[name]["params"],
            "threshold": model.threshold,
            "slope": float(model.sigmoid.coef_[0, 0]),
            "intercept": float(model.sigmoid.intercept_[0]),
            "raw": scores(truth, raw),
            "calibrated": scores(truth, calibrated),
            "adjusted": scores(truth, calibrated, model.threshold),
            "adjusted_counts": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            },
            "reliability": {
                "raw": reliability(truth, raw),
                "calibrated": reliability(truth, calibrated),
            },
        }
        print(name, result["models"][name]["adjusted"], flush=True)
    result["shap"] = explain(fitted[winner].pipeline, validation, settings.random_seed)
    return result


def run(
    settings: Settings, trials: int = 4, reuse_search: bool = False
) -> dict[str, Any]:
    """Store aggregate diagnostics locally and keep calibrated pipelines outside Git."""
    root = settings.artifacts_dir
    reports = root / "reports"
    checkpoint = reports / "search.json"
    search = (
        json.loads(checkpoint.read_text(encoding="utf-8"))
        if reuse_search
        else tune(settings, trials)
    )
    models = root / "models" / "phase5"
    models.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=root) as folder,
        threadpool_limits(limits=min(2, settings.threads)),
    ):
        stage = Path(folder)
        result = evaluate(settings, search, stage)
        summary = stage / "phase5.json"
        html = stage / "phase5.html"
        html.write_text(render(result), encoding="utf-8")
        summary.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        result["run_id"] = log_experiment(
            root / "mlflow", search, result, [checkpoint, summary, html]
        )
        summary.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for model in stage.glob("*.joblib"):
            model.replace(models / model.name)
        html.replace(reports / html.name)
        summary.replace(reports / summary.name)
    return result


def main() -> None:
    """Run the full phase or replay a completed search checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.toml"))
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--trials", type=int, default=4, help="Trials per family including baseline"
    )
    options.add_argument("--reuse-search", action="store_true")
    args = parser.parse_args()
    settings = load_settings(args.config)
    result = run(settings, args.trials, args.reuse_search)
    print(f"Selected by CV: {result['winner']}. MLflow run: {result['run_id']}")


if __name__ == "__main__":
    main()
