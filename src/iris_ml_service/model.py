"""Model loading, prediction, explanations, and metadata access."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from iris_ml_service.monitoring import DriftAssessment, assess_vector_drift


@dataclass(frozen=True)
class ModelBundle:
    model: Pipeline
    model_version: str
    feature_names: list[str]
    target_names: list[str]
    trained_at: str
    metrics: dict[str, Any]
    training_stats: dict[str, dict[str, float]]


@dataclass(frozen=True)
class Prediction:
    class_id: int
    species: str
    probabilities: list[dict[str, float | str]]
    drift: DriftAssessment


class IrisModelService:
    def __init__(self, bundle: ModelBundle) -> None:
        self.bundle = bundle

    @classmethod
    def load(cls, model_path: str | Path, metadata_path: str | Path | None = None) -> "IrisModelService":
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. Run `make train` first."
            )

        payload = joblib.load(model_path)
        if not isinstance(payload, dict) or "model" not in payload:
            raise ValueError("Model artifact is not a valid iris-mlops-api bundle.")

        metadata = dict(payload.get("metadata", {}))
        if metadata_path and Path(metadata_path).exists():
            metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))

        bundle = ModelBundle(
            model=payload["model"],
            model_version=metadata["model_version"],
            feature_names=list(metadata["feature_names"]),
            target_names=list(metadata["target_names"]),
            trained_at=metadata["trained_at"],
            metrics=dict(metadata["metrics"]),
            training_stats=dict(metadata["training_stats"]),
        )
        return cls(bundle=bundle)

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "model_version": self.bundle.model_version,
            "trained_at": self.bundle.trained_at,
            "feature_names": self.bundle.feature_names,
            "target_names": self.bundle.target_names,
            "metrics": self.bundle.metrics,
            "training_stats": self.bundle.training_stats,
        }

    def predict(self, vector: list[float]) -> Prediction:
        matrix = np.asarray([vector], dtype=float)
        class_id = int(self.bundle.model.predict(matrix)[0])
        probabilities = self.bundle.model.predict_proba(matrix)[0]
        species = self.bundle.target_names[class_id]
        drift = assess_vector_drift(
            vector=vector,
            feature_names=self.bundle.feature_names,
            training_stats=self.bundle.training_stats,
        )
        return Prediction(
            class_id=class_id,
            species=species,
            probabilities=[
                {"species": name, "probability": float(probability)}
                for name, probability in zip(self.bundle.target_names, probabilities, strict=True)
            ],
            drift=drift,
        )

    def explain(self, vector: list[float]) -> dict[str, Any]:
        """Return a compact linear explanation for the predicted class.

        The trained pipeline is StandardScaler -> LogisticRegression, so the class
        coefficient times the standardized feature value is a useful local signal.
        """

        scaler = self.bundle.model.named_steps["scaler"]
        classifier = self.bundle.model.named_steps["classifier"]
        scaled = scaler.transform(np.asarray([vector], dtype=float))[0]
        class_id = int(self.bundle.model.predict(np.asarray([vector], dtype=float))[0])
        coefficients = classifier.coef_[class_id]
        contributions = coefficients * scaled

        ranked = sorted(
            [
                {
                    "feature": name,
                    "contribution": float(contribution),
                    "z_score": float(z_score),
                }
                for name, contribution, z_score in zip(
                    self.bundle.feature_names,
                    contributions,
                    scaled,
                    strict=True,
                )
            ],
            key=lambda item: abs(item["contribution"]),
            reverse=True,
        )
        return {
            "predicted_species": self.bundle.target_names[class_id],
            "baseline_note": (
                "Contributions are logistic-regression class weights multiplied by "
                "standardized feature values."
            ),
            "top_contributions": ranked,
        }

