from __future__ import annotations

from fastapi.testclient import TestClient

from iris_ml_service.main import create_app
from iris_ml_service.settings import Settings
from iris_ml_service.train import train


def test_prediction_flow(tmp_path):
    model_path = tmp_path / "iris_classifier.joblib"
    metadata_path = tmp_path / "model-metadata.json"
    train(output_path=model_path, metadata_path=metadata_path)

    app = create_app(
        Settings(model_path=str(model_path), model_metadata_path=str(metadata_path))
    )
    with TestClient(app) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        response = client.post(
            "/predict",
            json={
                "sepal_length_cm": 5.1,
                "sepal_width_cm": 3.5,
                "petal_length_cm": 1.4,
                "petal_width_cm": 0.2,
            },
        )

    payload = response.json()
    assert response.status_code == 200
    assert payload["species"] == "setosa"
    assert len(payload["probabilities"]) == 3
    assert payload["model_version"].startswith("iris-logreg-")


def test_batch_limit(tmp_path):
    model_path = tmp_path / "iris_classifier.joblib"
    metadata_path = tmp_path / "model-metadata.json"
    train(output_path=model_path, metadata_path=metadata_path)

    app = create_app(
        Settings(
            model_path=str(model_path),
            model_metadata_path=str(metadata_path),
            max_batch_size=1,
        )
    )
    with TestClient(app) as client:
        response = client.post(
            "/predict-batch",
            json={
                "items": [
                    {
                        "sepal_length_cm": 5.1,
                        "sepal_width_cm": 3.5,
                        "petal_length_cm": 1.4,
                        "petal_width_cm": 0.2,
                    },
                    {
                        "sepal_length_cm": 6.2,
                        "sepal_width_cm": 3.4,
                        "petal_length_cm": 5.4,
                        "petal_width_cm": 2.3,
                    },
                ]
            },
        )

    assert response.status_code == 413
