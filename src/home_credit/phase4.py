"""Train four CPU baselines using the fixed Home Credit evaluation protocol."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from home_credit.config import Settings, load_settings
from home_credit.evaluation.metrics import THRESHOLD
from home_credit.evaluation.report import render_report
from home_credit.training.benchmark import benchmark
from home_credit.training.data import (
    FOLDS,
    HOLDOUT,
    HOLDOUT_FRACTION,
    fixed_split,
    load_training,
)
from home_credit.training.models import package_version


def run(settings: Settings) -> dict[str, Any]:
    """Publish fitted development models and aggregate diagnostics after successful fits."""
    root = settings.artifacts_dir
    models = root / "models" / "phase4"
    reports = root / "reports"
    models.mkdir(exist_ok=True, parents=True)
    x, labels = load_training(settings)
    plan = fixed_split(labels, settings.random_seed, root / "splits" / "phase4.parquet")
    y = labels.to_numpy()
    counts = {}
    for fold in (HOLDOUT, *range(FOLDS)):
        part = y[plan == fold]
        counts[str(fold)] = {"n": len(part), "positive": int(np.sum(part))}
    print(f"Partitions (-1 = holdout): {counts}", flush=True)
    threads = min(2, settings.threads)
    with TemporaryDirectory(dir=root) as temp, threadpool_limits(limits=threads):
        stage = Path(temp)
        result = benchmark(x, y, plan, settings.random_seed, threads, stage)
        result["protocol"] = {
            "seed": settings.random_seed,
            "holdout_fraction": HOLDOUT_FRACTION,
            "folds": FOLDS,
            "threshold": THRESHOLD,
            "partitions": counts,
            "threads": threads,
            "versions": {
                p: package_version(p)
                for p in ("scikit-learn", "lightgbm", "xgboost", "numpy", "pandas")
            },
        }
        summary = stage / "benchmark.json"
        summary.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        html = stage / "benchmark.html"
        html.write_text(render_report(result), encoding="utf-8")
        for model in stage.glob("*.joblib"):
            model.replace(models / model.name)
        html.replace(reports / html.name)
        summary.replace(reports / summary.name)
    return result


def main() -> None:
    """Run the full baseline suite sequentially on local labeled features."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.toml"))
    settings = load_settings(parser.parse_args().config)
    run(settings)
    print(f"Report: {settings.artifacts_dir / 'reports' / 'benchmark.json'}")


if __name__ == "__main__":
    main()
