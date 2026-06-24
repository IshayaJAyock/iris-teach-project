"""FastAPI entrypoint for the Iris classifier service."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from iris_ml_service.model import IrisModelService
from iris_ml_service.monitoring import PREDICTION_COUNTER, PREDICTION_LATENCY, DriftWindow
from iris_ml_service.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ExplanationResponse,
    HealthResponse,
    IrisFeatures,
    PredictionResponse,
)
from iris_ml_service.settings import Settings


def create_app(app_settings: Settings | None = None) -> FastAPI:
    settings = app_settings or Settings.from_env()
    logging.basicConfig(level=settings.log_level)
    logger = logging.getLogger(__name__)

    model_service: IrisModelService | None = None
    drift_window: DriftWindow | None = None

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        nonlocal model_service, drift_window
        model_service = IrisModelService.load(
            model_path=settings.model_path,
            metadata_path=settings.model_metadata_path,
        )
        drift_window = DriftWindow(
            feature_names=model_service.bundle.feature_names,
            window_size=settings.drift_window_size,
        )
        logger.info("Loaded model version %s", model_service.bundle.model_version)
        yield

    app = FastAPI(
        title="Iris MLOps API",
        version="0.1.0",
        description="Production-style Iris classifier with drift checks and CI/CD deployment assets.",
        lifespan=lifespan,
    )

    def service() -> IrisModelService:
        if model_service is None:
            raise HTTPException(status_code=503, detail="Model is not loaded yet.")
        return model_service

    def drift_monitor() -> DriftWindow:
        if drift_window is None:
            raise HTTPException(status_code=503, detail="Drift monitor is not ready yet.")
        return drift_window

    def prediction_response(features: IrisFeatures, request_id: str) -> PredictionResponse:
        active_service = service()
        vector = features.as_vector()
        start = time.perf_counter()
        prediction = active_service.predict(vector)
        PREDICTION_LATENCY.observe(time.perf_counter() - start)
        PREDICTION_COUNTER.labels(species=prediction.species).inc()
        drift_monitor().append(vector)

        return PredictionResponse(
            request_id=request_id,
            model_version=active_service.bundle.model_version,
            species=prediction.species,
            class_id=prediction.class_id,
            probabilities=prediction.probabilities,
            drift={
                "is_outlier": prediction.drift.is_outlier,
                "max_abs_z_score": prediction.drift.max_abs_z_score,
                "outlier_features": prediction.drift.outlier_features,
            },
        )

    @app.get("/healthz", response_model=HealthResponse, tags=["Operations"])
    def healthz() -> HealthResponse:
        return HealthResponse(
            status="ok" if model_service else "starting",
            app_env=settings.app_env,
            model_loaded=model_service is not None,
            model_version=model_service.bundle.model_version if model_service else None,
        )

    @app.get("/readyz", response_model=HealthResponse, tags=["Operations"])
    def readyz() -> HealthResponse:
        response = healthz()
        if not response.model_loaded:
            raise HTTPException(status_code=503, detail="Model is not ready.")
        return response

    @app.get("/metadata", tags=["Model"])
    def metadata() -> dict[str, object]:
        return service().metadata

    @app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
    def predict(features: IrisFeatures) -> PredictionResponse:
        return prediction_response(features=features, request_id=str(uuid4()))

    @app.post("/predict-batch", response_model=BatchPredictionResponse, tags=["Inference"])
    def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
        if len(payload.items) > settings.max_batch_size:
            raise HTTPException(
                status_code=413,
                detail=f"Batch size exceeds MAX_BATCH_SIZE={settings.max_batch_size}.",
            )

        request_id = str(uuid4())
        predictions = [
            prediction_response(features=item, request_id=f"{request_id}:{index}")
            for index, item in enumerate(payload.items)
        ]
        return BatchPredictionResponse(
            request_id=request_id,
            model_version=service().bundle.model_version,
            predictions=predictions,
        )

    @app.post("/explain", response_model=ExplanationResponse, tags=["Model"])
    def explain(features: IrisFeatures) -> ExplanationResponse:
        active_service = service()
        explanation = active_service.explain(features.as_vector())
        return ExplanationResponse(
            request_id=str(uuid4()),
            model_version=active_service.bundle.model_version,
            predicted_species=explanation["predicted_species"],
            baseline_note=explanation["baseline_note"],
            top_contributions=explanation["top_contributions"],
        )

    @app.get("/drift", tags=["Operations"])
    def drift() -> dict[str, object]:
        active_service = service()
        return drift_monitor().snapshot(training_stats=active_service.bundle.training_stats)

    @app.get("/metrics", tags=["Operations"])
    def metrics() -> Response:
        # Touch counters so dashboards show zero-value series before traffic arrives.
        for species in service().bundle.target_names:
            PREDICTION_COUNTER.labels(species=species)
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()

