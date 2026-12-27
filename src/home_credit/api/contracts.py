"""Shared wire types without importing the training or serving runtime."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, FiniteFloat

Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class ModelInfo(BaseModel):
    """Metadata for a trusted local model."""

    model: Literal["lightgbm", "xgboost"]
    model_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    probability_type: Literal["raw"] = "raw"


class Prediction(ModelInfo):
    probability: Probability


class Explanation(Prediction):
    """One raw probability with its additive TreeSHAP terms in log odds."""

    base_log_odds: FiniteFloat
    contributions: dict[str, FiniteFloat] = Field(min_length=1)
