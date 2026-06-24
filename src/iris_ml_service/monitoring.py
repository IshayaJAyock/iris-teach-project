"""In-process observability helpers.

External production systems should scrape /metrics and persist logs. This module keeps
only enough state to provide a simple rolling drift signal without adding infrastructure.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import Lock

import numpy as np
from prometheus_client import Counter, Histogram


PREDICTION_COUNTER = Counter(
    "iris_predictions_total",
    "Number of Iris prediction requests by predicted class.",
    ["species"],
)

PREDICTION_LATENCY = Histogram(
    "iris_prediction_latency_seconds",
    "Prediction latency in seconds.",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

DRIFT_OUTLIER_COUNTER = Counter(
    "iris_drift_outliers_total",
    "Number of feature vectors with at least one feature beyond the z-score threshold.",
)


@dataclass(frozen=True)
class DriftAssessment:
    is_outlier: bool
    max_abs_z_score: float
    outlier_features: list[str]


class DriftWindow:
    """Thread-safe rolling feature window for lightweight online data checks."""

    def __init__(self, feature_names: list[str], window_size: int) -> None:
        self._feature_names = feature_names
        self._values: deque[list[float]] = deque(maxlen=window_size)
        self._lock = Lock()

    def append(self, vector: list[float]) -> None:
        with self._lock:
            self._values.append(vector)

    def snapshot(self, training_stats: dict[str, dict[str, float]]) -> dict[str, object]:
        with self._lock:
            values = list(self._values)

        if not values:
            return {"window_size": 0, "features": []}

        matrix = np.asarray(values, dtype=float)
        features: list[dict[str, float | str]] = []
        for index, name in enumerate(self._feature_names):
            train_mean = training_stats[name]["mean"]
            train_std = training_stats[name]["std"] or 1.0
            rolling_mean = float(matrix[:, index].mean())
            mean_shift_z = (rolling_mean - train_mean) / train_std
            features.append(
                {
                    "feature": name,
                    "rolling_mean": rolling_mean,
                    "training_mean": train_mean,
                    "mean_shift_z": float(mean_shift_z),
                }
            )

        return {"window_size": len(values), "features": features}


def assess_vector_drift(
    vector: list[float],
    feature_names: list[str],
    training_stats: dict[str, dict[str, float]],
    threshold: float = 3.0,
) -> DriftAssessment:
    z_scores: list[float] = []
    outlier_features: list[str] = []

    for value, name in zip(vector, feature_names, strict=True):
        mean = training_stats[name]["mean"]
        std = training_stats[name]["std"] or 1.0
        z_score = (value - mean) / std
        z_scores.append(float(z_score))
        if abs(z_score) >= threshold:
            outlier_features.append(name)

    assessment = DriftAssessment(
        is_outlier=bool(outlier_features),
        max_abs_z_score=float(max(abs(score) for score in z_scores)),
        outlier_features=outlier_features,
    )
    if assessment.is_outlier:
        DRIFT_OUTLIER_COUNTER.inc()
    return assessment

