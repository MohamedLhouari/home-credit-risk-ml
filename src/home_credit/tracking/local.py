"""Track aggregate metrics with an explicit local MLflow SQLite store."""

import os
from pathlib import Path
from time import time
from typing import Any


def local_client(root: Path) -> Any:
    """Use a local client regardless of the shell's tracking server configuration."""
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    from mlflow import MlflowClient

    root.mkdir(exist_ok=True, parents=True)
    return MlflowClient(
        tracking_uri="sqlite:///" + (root / "tracking.db").resolve().as_posix()
    )


def log_experiment(
    root: Path, search: dict[str, Any], result: dict[str, Any], reports: list[Path]
) -> str:
    """Log a parent benchmark and one nested run per finished Optuna trial."""
    client = local_client(root)
    from mlflow.entities import Metric, Param

    name = "home-credit-phase5"
    experiment = client.get_experiment_by_name(name)
    location = (root / "files").resolve().as_uri()
    if experiment and experiment.artifact_location.rstrip("/") != location:
        raise ValueError("The MLflow experiment does not point to this local folder")
    experiment_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(name, artifact_location=location)
    )
    parent = client.create_run(
        experiment_id, run_name="development-selection"
    ).info.run_id
    try:
        for family, study in search["studies"].items():
            for trial in study["trials"]:
                run = client.create_run(
                    experiment_id,
                    run_name=f"{family}-{trial['number']}",
                    tags={
                        "mlflow.parentRunId": parent,
                        "family": family,
                        "selected": str(study["best"] == trial["number"]),
                    },
                ).info.run_id
                try:
                    timestamp = int(time() * 1000)
                    metrics = [Metric("cv_roc_auc", trial["roc_auc"], timestamp, 0)]
                    for fold, values in enumerate(trial["folds"]):
                        metrics.extend(
                            Metric(f"fold_{k}", v, timestamp, fold)
                            for k, v in values.items()
                        )
                    client.log_batch(
                        run,
                        metrics=metrics,
                        params=[Param(k, str(v)) for k, v in trial["params"].items()],
                    )
                except Exception:
                    client.set_terminated(run, "FAILED")
                    raise
                client.set_terminated(run)
        summary = {
            "seed": search["seed"],
            "winner": result["winner"],
            "development_rows": search["development"],
            "features": len(search["columns"]),
            **result["versions"],
        }
        metrics = [
            Metric(f"{family}_{stage}_{key}", val, int(time() * 1000), 0)
            for family, model in result["models"].items()
            for stage in ("raw", "calibrated", "adjusted")
            for key, val in model[stage].items()
        ]
        client.log_batch(
            parent,
            metrics=metrics,
            params=[Param(k, str(v)) for k, v in summary.items()],
        )
        for path in reports:
            client.log_artifact(parent, str(path))
    except Exception:
        client.set_terminated(parent, "FAILED")
        raise
    client.set_terminated(parent)
    return parent
