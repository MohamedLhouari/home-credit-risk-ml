"""Connect to the local API and expose allowlisted aggregate validation metrics."""

import json
import os
from http.client import HTTPConnection, HTTPException

from pydantic import BaseModel, ConfigDict, PositiveInt

from home_credit.api.contracts import Explanation, ModelInfo, Probability
from home_credit.config import Settings
from home_credit.inference.schema import Features


class ServiceError(Exception):
    """A safe message for the demonstration UI."""


def score(features: Features, port: int = 8000) -> Explanation:
    """Request a single coherent score and explanation without redirects or proxies."""
    host = os.environ.get("HOME_CREDIT_API_HOST", "127.0.0.1")
    if host not in {"127.0.0.1", "api"}:
        raise ServiceError("Use the local API or the Compose service named api.")
    connection = HTTPConnection(host, port, timeout=60)
    try:
        connection.request(
            "POST",
            "/explain",
            body=features.model_dump_json(),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if response.status != 200:
            raise ServiceError(
                f"Explanation unavailable (HTTP {response.status}). Check the API version."
            )
        return Explanation.model_validate_json(response.read())
    except (OSError, HTTPException) as exc:
        raise ServiceError(
            "Cannot reach the local scoring API. Start FastAPI and retry."
        ) from exc
    except ValueError as exc:
        raise ServiceError(
            "Unexpected response from the local API. Check the API version."
        ) from exc
    finally:
        connection.close()


class Metrics(BaseModel):
    """Raw holdout metrics, with classification measures at the 0.50 threshold."""

    model_config = ConfigDict(strict=True)
    roc_auc: Probability
    pr_auc_ap: Probability
    brier: Probability
    precision: Probability
    recall: Probability
    f1: Probability


class Evaluation(BaseModel):
    """Small aggregate subset of the Phase 5 report for the active winner."""

    model_config = ConfigDict(strict=True)
    holdout_rows: PositiveInt
    cv_roc_auc: Probability
    raw: Metrics
    calibrated_brier: Probability


def evaluation(settings: Settings, active: ModelInfo) -> Evaluation | None:
    """Hide missing, invalid or mismatched reports, including stale model digests."""
    reports = settings.artifacts_dir / "reports"
    try:
        inference = json.loads((reports / "inference.json").read_text(encoding="utf-8"))
        if (
            inference["model"] != active.model
            or inference["model_sha256"] != active.model_sha256
            or inference["probability"] != "raw"
        ):
            return None
        study = json.loads((reports / "phase5.json").read_text(encoding="utf-8"))
        if study["winner"] != active.model:
            return None
        result = study["models"][active.model]
        return Evaluation(
            holdout_rows=study["holdout_rows"],
            cv_roc_auc=result["cv_roc_auc"],
            raw=result["raw"],
            calibrated_brier=result["calibrated"]["brier"],
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None
