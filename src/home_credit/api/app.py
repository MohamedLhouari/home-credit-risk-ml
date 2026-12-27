"""FastAPI application factory. Load the local pipeline once during startup."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

from fastapi import Body, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from home_credit.api.contracts import Explanation, ModelInfo, Prediction, Probability
from home_credit.config import Settings, load_settings
from home_credit.inference.schema import Features
from home_credit.inference.scoring import COLUMNS, Predictor, load_predictor

MAX_BATCH = 128


class BatchPrediction(ModelInfo):
    probabilities: list[Probability]


class Metadata(ModelInfo):
    features: tuple[str, ...]
    max_batch_size: int


class InputIssue(BaseModel):
    location: list[str | int]
    type: str


class InvalidRequest(BaseModel):
    detail: list[InputIssue]


def create_app(settings: Settings | None = None) -> FastAPI:
    """Serve the Phase 5 winner with the same validated inputs as batch inference."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = settings or load_settings(Path("configs/default.toml"))
        app.state.predictor = load_predictor(config)
        yield
        del app.state.predictor

    app = FastAPI(
        title="Home Credit Risk",
        version=version("home-credit-risk-ml"),
        lifespan=lifespan,
        description="Local educational scoring of engineered inputs. No lending decisions.",
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_input(
        request: Request, error: RequestValidationError
    ) -> JSONResponse:
        # Never echo feature values, unknown field names or the original payload.
        issues = [
            {
                "location": [
                    part
                    if isinstance(part, int) or part in COLUMNS or part == "body"
                    else "unknown"
                    for part in item["loc"]
                ],
                "type": item["type"],
            }
            for item in error.errors()[:10]
        ]
        return JSONResponse(status_code=422, content={"detail": issues})

    @app.get("/health")
    def health() -> dict[str, str]:
        """Successful startup requires a compatible model."""
        return {"status": "ready"}

    @app.get("/model")
    def metadata() -> Metadata:
        """Show model identity and ordered feature names. Types are in OpenAPI."""
        model: Predictor = app.state.predictor
        return Metadata(
            model=model.family,
            model_sha256=model.model_id,
            features=COLUMNS,
            max_batch_size=MAX_BATCH,
        )

    errors = {
        422: {"model": InvalidRequest, "description": "Invalid engineered features"}
    }

    @app.post("/predict", responses=errors)
    def predict(application: Features) -> Prediction:
        """Estimate the positive-class probability of one engineered application."""
        model: Predictor = app.state.predictor
        return Prediction(
            model=model.family,
            model_sha256=model.model_id,
            probability=float(model.predict([application])[0]),
        )

    @app.post("/explain", responses=errors)
    def explain(application: Features) -> Explanation:
        """Return the raw score and signed local contributions for one request."""
        model: Predictor = app.state.predictor
        terms = model.explain(application)
        return Explanation(
            model=model.family,
            model_sha256=model.model_id,
            probability=terms["raw_probability"],
            base_log_odds=terms["base_log_odds"],
            contributions=terms["contributions"],
        )

    @app.post("/predict/batch", responses=errors)
    def predict_batch(
        applications: Annotated[
            list[Features], Body(min_length=1, max_length=MAX_BATCH)
        ],
    ) -> BatchPrediction:
        """Return one probability per application in request order."""
        model: Predictor = app.state.predictor
        return BatchPrediction(
            model=model.family,
            model_sha256=model.model_id,
            probabilities=model.predict(applications).tolist(),
        )

    return app
