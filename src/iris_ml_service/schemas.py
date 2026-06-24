"""API schemas shared by prediction and metadata endpoints."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


PositiveCm = Annotated[
    float,
    Field(
        gt=0,
        le=20,
        description="Botanical measurement in centimeters. The upper bound catches unit mistakes.",
    ),
]


class IrisFeatures(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "sepal_length_cm": 5.1,
                "sepal_width_cm": 3.5,
                "petal_length_cm": 1.4,
                "petal_width_cm": 0.2,
            }
        },
    )

    sepal_length_cm: PositiveCm = Field(alias="sepal_length")
    sepal_width_cm: PositiveCm = Field(alias="sepal_width")
    petal_length_cm: PositiveCm = Field(alias="petal_length")
    petal_width_cm: PositiveCm = Field(alias="petal_width")

    def as_vector(self) -> list[float]:
        return [
            self.sepal_length_cm,
            self.sepal_width_cm,
            self.petal_length_cm,
            self.petal_width_cm,
        ]


class BatchPredictionRequest(BaseModel):
    items: list[IrisFeatures] = Field(min_length=1)


class Probability(BaseModel):
    species: str
    probability: float


class DriftSignal(BaseModel):
    is_outlier: bool
    max_abs_z_score: float
    outlier_features: list[str]


class PredictionResponse(BaseModel):
    request_id: str
    model_version: str
    species: str
    class_id: int
    probabilities: list[Probability]
    drift: DriftSignal


class BatchPredictionResponse(BaseModel):
    request_id: str
    model_version: str
    predictions: list[PredictionResponse]


class FeatureContribution(BaseModel):
    feature: str
    contribution: float
    z_score: float


class ExplanationResponse(BaseModel):
    request_id: str
    model_version: str
    predicted_species: str
    baseline_note: str
    top_contributions: list[FeatureContribution]


class HealthResponse(BaseModel):
    status: str
    app_env: str
    model_loaded: bool
    model_version: str | None

