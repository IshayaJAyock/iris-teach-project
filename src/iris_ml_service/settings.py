"""Environment-driven application settings."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_name: str = "iris-mlops-api"
    app_env: str = "local"
    log_level: str = "INFO"
    model_path: str = "models/iris_classifier.joblib"
    model_metadata_path: str = "models/model-metadata.json"
    drift_window_size: int = 128
    max_batch_size: int = 64

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            app_env=os.getenv("APP_ENV", cls.app_env),
            log_level=os.getenv("LOG_LEVEL", cls.log_level),
            model_path=os.getenv("MODEL_PATH", cls.model_path),
            model_metadata_path=os.getenv("MODEL_METADATA_PATH", cls.model_metadata_path),
            drift_window_size=int(os.getenv("DRIFT_WINDOW_SIZE", str(cls.drift_window_size))),
            max_batch_size=int(os.getenv("MAX_BATCH_SIZE", str(cls.max_batch_size))),
        )

