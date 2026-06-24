# System Design

## Goal

Deploy an Iris species classifier as a small but realistic MLOps system. The
dataset is tiny, so the architecture intentionally demonstrates production
habits instead of raw model complexity: reproducible training, validated inputs,
containerized serving, CI/CD gates, cloud infrastructure as code, metrics, and
drift signals.

## Non-Goals

- A complex deep learning model. Iris is tabular and linearly separable enough
  that a logistic regression pipeline is appropriate.
- A database. The service is stateless and stores the model artifact inside the
  container image.
- Online learning in production. Retraining should happen in CI or a scheduled
  training pipeline, then ship a new artifact.

## High-Level Architecture

```mermaid
flowchart TB
    subgraph Dev["Development"]
        A["Code + tests"]
        B["Training code"]
        C["Dockerfile"]
        D["render.yaml"]
    end

    subgraph CI["GitHub Actions"]
        E["Install dependencies"]
        F["Train artifact"]
        G["Ruff lint"]
        H["Pytest"]
        I["Docker build"]
        J["Container smoke test"]
        K["Trigger Render hook"]
    end

    subgraph Cloud["Render"]
        L["Docker web service"]
        M["FastAPI app"]
        N["Model artifact"]
        O["/metrics"]
        P["/healthz"]
    end

    A --> E
    B --> F
    C --> I
    D --> L
    E --> F --> G --> H --> I --> J --> K --> L
    L --> M
    M --> N
    M --> O
    M --> P
```

## Runtime Request Flow

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI
    participant Validator as Pydantic
    participant Model as IrisModelService
    participant Metrics as Prometheus registry
    participant Drift as DriftWindow

    Client->>API: POST /predict
    API->>Validator: Validate feature schema and bounds
    Validator-->>API: Typed IrisFeatures
    API->>Model: Predict species and probabilities
    Model-->>API: Prediction + per-vector drift signal
    API->>Metrics: Count prediction and observe latency
    API->>Drift: Append feature vector to rolling window
    API-->>Client: Species, probabilities, model version, drift
```

## Components

### Training Pipeline

Implementation: `src/iris_ml_service/train.py`

The training pipeline loads `sklearn.datasets.load_iris`, performs a stratified
train/test split, evaluates with 5-fold stratified cross-validation, trains a
`StandardScaler + LogisticRegression` pipeline, and writes two artifacts:

- `models/iris_classifier.joblib`: model plus metadata bundle
- `models/model-metadata.json`: readable model metadata for CI artifacts and audits

Rationale: the scaler and classifier are saved as one sklearn `Pipeline`, so the
same transformation used during training is guaranteed during inference.

### Inference API

Implementation: `src/iris_ml_service/main.py`

The API exposes:

- `GET /healthz`: process and model load health
- `GET /readyz`: readiness check used by orchestration
- `GET /metadata`: model version, features, labels, metrics, and training stats
- `POST /predict`: single prediction
- `POST /predict-batch`: bounded batch prediction
- `POST /explain`: logistic-regression feature contributions
- `GET /drift`: rolling live feature summary compared with training stats
- `GET /metrics`: Prometheus metrics

Rationale: health, readiness, metadata, and metrics are operational endpoints.
They are not nice-to-have extras; they let CI, cloud health checks, and humans
understand whether the model service is alive and which model is running.

### Validation

Implementation: `src/iris_ml_service/schemas.py`

Pydantic validates all feature values as positive centimeter measurements with
an upper bound. The upper bound is deliberately generous but catches common
unit mistakes such as millimeters accidentally sent as centimeters.

Rationale: model input validation should happen before model invocation. Bad
payloads are client errors, not model behavior.

### Observability

Implementation: `src/iris_ml_service/monitoring.py`

The service records:

- prediction counts by species
- prediction latency histogram
- drift outlier count
- rolling feature means for recent traffic

Rationale: even a simple model needs visibility. Metrics make failures and
behavior shifts observable after deployment.

### Drift Detection

Each request is compared against training-set feature statistics using z-scores.
The `/drift` endpoint also compares rolling live means against training means.

Rationale: this is intentionally lightweight. In a larger system, these signals
would feed Evidently, WhyLabs, Arize, Prometheus alert rules, or a scheduled
retraining pipeline.

### CI/CD

Implementation: `.github/workflows/ci-cd.yml`

The pipeline has three stages:

1. `quality`: install, train, lint, test, and upload model metadata
2. `container`: build Docker image, run it, wait for `/healthz`, call `/predict`,
   and publish to GitHub Container Registry on `main`
3. `deploy-render`: trigger Render only after the container stage passes

Rationale: production deploys should be gated by tests and a real container
smoke test. A unit test alone does not prove the image boots in cloud-like
conditions.

### Cloud Runtime

Implementation: `render.yaml`

Render runs the Dockerfile as a web service. The model is trained during image
build, then served from `/app/models/iris_classifier.joblib`.

Rationale: building the artifact into the image makes the deployed unit
immutable. The container image and model artifact move together.

## Security And Reliability

- The container runs as a non-root user.
- Secrets are not required for the app itself.
- Render deploys are triggered through a GitHub secret, not committed to code.
- The service is stateless, so replacement deploys are simple.
- Batch size is bounded with `MAX_BATCH_SIZE`.
- Invalid payloads return 422 or 413 before model execution.

## Innovative Extensions Included

- Model version is a stable hash of training data, metrics, and sklearn version.
- The API returns model version with every prediction for traceability.
- `/explain` gives local feature contribution signals from the linear model.
- `/drift` gives online monitoring without requiring a database.
- CI uploads model metadata as a workflow artifact for auditability.
- Render production deploys are controlled by CI, not by raw git push.

## Production Evolution Path

For a larger model or real business dataset, the same architecture can evolve by:

- Moving model artifacts to S3, GCS, or an MLflow Model Registry
- Adding scheduled retraining via GitHub Actions cron, Airflow, Prefect, or Dagster
- Storing prediction logs in a warehouse
- Running canary deployments with separate Render services
- Adding OpenTelemetry traces
- Adding data contracts with Great Expectations or Pandera
- Replacing the in-memory drift window with Prometheus recording rules or a stream processor

