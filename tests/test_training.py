from __future__ import annotations

import json

from iris_ml_service.train import train


def test_training_writes_model_and_metadata(tmp_path):
    model_path = tmp_path / "iris_classifier.joblib"
    metadata_path = tmp_path / "model-metadata.json"

    metadata = train(output_path=model_path, metadata_path=metadata_path)

    assert model_path.exists()
    assert metadata_path.exists()
    assert metadata["metrics"]["test_accuracy"] >= 0.9
    assert metadata["model_version"].startswith("iris-logreg-")

    persisted = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert persisted["feature_names"] == [
        "sepal_length_cm",
        "sepal_width_cm",
        "petal_length_cm",
        "petal_width_cm",
    ]

