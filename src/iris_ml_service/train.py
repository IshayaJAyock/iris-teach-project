"""Train and package the Iris classifier.

This module is intentionally deterministic. A stable training process lets CI decide
whether changes are real regressions instead of random fluctuations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=500,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def _feature_stats(matrix: np.ndarray, feature_names: list[str]) -> dict[str, dict[str, float]]:
    return {
        name: {
            "mean": float(matrix[:, index].mean()),
            "std": float(matrix[:, index].std(ddof=0)),
        }
        for index, name in enumerate(feature_names)
    }


def _stable_version(matrix: np.ndarray, target: np.ndarray, metrics: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    digest.update(matrix.tobytes())
    digest.update(target.tobytes())
    digest.update(json.dumps(metrics, sort_keys=True).encode("utf-8"))
    digest.update(sklearn.__version__.encode("utf-8"))
    return f"iris-logreg-{digest.hexdigest()[:12]}"


def train(output_path: Path, metadata_path: Path) -> dict[str, Any]:
    iris = load_iris()
    feature_names = [
        "sepal_length_cm",
        "sepal_width_cm",
        "petal_length_cm",
        "petal_width_cm",
    ]
    target_names = [str(name) for name in iris.target_names]
    matrix = iris.data.astype(float)
    target = iris.target.astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        matrix,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    pipeline = build_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(pipeline, x_train, y_train, cv=cv, scoring="accuracy")
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)
    metrics: dict[str, Any] = {
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "cv_accuracy_mean": float(cv_scores.mean()),
        "cv_accuracy_std": float(cv_scores.std()),
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        ),
    }

    metadata: dict[str, Any] = {
        "model_version": _stable_version(matrix, target, metrics),
        "trained_at": datetime.now(UTC).isoformat(),
        "algorithm": "StandardScaler + LogisticRegression",
        "dataset": "sklearn.datasets.load_iris",
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "feature_names": feature_names,
        "target_names": target_names,
        "metrics": metrics,
        "training_stats": _feature_stats(matrix, feature_names),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": pipeline, "metadata": metadata}, output_path)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and package the Iris classifier.")
    parser.add_argument("--model-path", type=Path, default=Path("models/iris_classifier.joblib"))
    parser.add_argument("--metadata-path", type=Path, default=Path("models/model-metadata.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = train(output_path=args.model_path, metadata_path=args.metadata_path)
    print(json.dumps({"model_version": metadata["model_version"], "metrics": metadata["metrics"]}))


if __name__ == "__main__":
    main()

