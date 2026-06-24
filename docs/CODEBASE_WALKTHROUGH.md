# Codebase Walkthrough And Deployment Readiness Guide

This document explains how to understand the Iris MLOps codebase from a
requirements, architecture, Python implementation, and cloud deployment point
of view.

The project is intentionally small, but it is structured like a real machine
learning service:

- train a deterministic model
- package the model with metadata
- serve predictions through an API
- validate inputs before inference
- expose health, metrics, metadata, explanations, and drift signals
- test the training and serving paths
- containerize the app
- deploy through CI/CD and cloud infrastructure as code

## 1. Requirement Gathering View

Before reading the files, understand the product requirement the code is trying
to satisfy.

### Business Goal

Deploy a machine learning model that predicts Iris flower species from four
measurements:

- sepal length in cm
- sepal width in cm
- petal length in cm
- petal width in cm

The service should be easy to run locally, safe to test in CI, and ready for
cloud deployment.

### Primary Users

- ML engineer: owns model training, evaluation, and retraining.
- Backend engineer: owns API design, validation, and runtime behavior.
- MLOps engineer: owns Docker, CI/CD, secrets, deployment, monitoring, and rollback.
- API consumer: sends measurements and receives predictions.

### Functional Requirements

- Train an Iris classifier.
- Save the trained model artifact.
- Save readable model metadata.
- Serve single predictions.
- Serve bounded batch predictions.
- Return class probabilities.
- Return the model version with every response.
- Provide a lightweight explanation endpoint.
- Provide health and readiness endpoints.
- Provide drift and metrics endpoints.

### Non-Functional Requirements

- Reproducible training.
- Validated input schema.
- Stateless backend service.
- Containerized runtime.
- Automated CI checks.
- Cloud deploy through GitHub and Render.
- Production deploy only after quality checks pass.
- No secrets committed to the repository.

## 2. Mental Model Of The System

The repository has four layers:

1. ML layer: trains and packages the model.
2. API layer: loads the model and serves predictions.
3. Operations layer: monitoring, health checks, Docker, CI/CD.
4. Documentation layer: explains design, usage, and deployment.

```mermaid
flowchart TB
    A["Iris dataset"] --> B["Training pipeline"]
    B --> C["Model artifact"]
    B --> D["Metadata JSON"]
    C --> E["FastAPI backend"]
    D --> E
    E --> F["Prediction endpoints"]
    E --> G["Operational endpoints"]
    F --> H["API consumer"]
    G --> I["Render health checks and metrics"]
    J["GitHub Actions"] --> B
    J --> K["Docker build"]
    K --> L["Render deployment"]
```

## 3. Repository Structure

```text
.
+-- .env.example
+-- .github/
|   +-- workflows/
|       +-- ci-cd.yml
+-- .gitignore
+-- .dockerignore
+-- Dockerfile
+-- Makefile
+-- MODEL_CARD.md
+-- README.md
+-- docs/
|   +-- API_EXAMPLES.md
|   +-- CODEBASE_WALKTHROUGH.md
|   +-- IMPLEMENTATION_GUIDE.md
|   +-- SYSTEM_DESIGN.md
+-- models/
|   +-- .gitkeep
+-- pyproject.toml
+-- render.yaml
+-- runtime.txt
+-- scripts/
|   +-- healthcheck.py
+-- src/
|   +-- iris_ml_service/
|       +-- __init__.py
|       +-- main.py
|       +-- model.py
|       +-- monitoring.py
|       +-- schemas.py
|       +-- settings.py
|       +-- train.py
+-- tests/
    +-- test_api.py
    +-- test_training.py
```

## 4. Folder-By-Folder Breakdown

### `src/iris_ml_service/`

This is the backend application package. It contains all Python code used to
train, load, serve, validate, and monitor the model.

Rationale:

- Keeping source code under `src/` prevents accidental imports from the project
  root and makes packaging behavior closer to production.
- Grouping all runtime modules under `iris_ml_service` gives the app a clear
  Python namespace.

### `tests/`

Contains automated checks for the model training pipeline and API behavior.

Rationale:

- ML projects need tests for both code correctness and artifact creation.
- The API tests train a temporary model so they do not depend on a committed
  binary artifact.

### `models/`

Holds generated model artifacts:

- `iris_classifier.joblib`
- `model-metadata.json`

Only `.gitkeep` is committed. The model files are generated locally, in CI, or
during Docker image build.

Rationale:

- Generated artifacts should not be committed by default.
- CI and Docker can produce the artifact consistently from source code.

### `scripts/`

Contains operational helper scripts. Currently it has the container
healthcheck.

Rationale:

- Operational scripts belong outside the app package unless they are imported
  by the application itself.
- The Docker healthcheck uses only the Python standard library so it does not
  need `curl` or other extra container packages.

### `.github/workflows/`

Contains GitHub Actions CI/CD automation.

Rationale:

- CI/CD belongs in version control.
- Anyone reviewing the repository can see exactly what checks happen before
  deployment.

### `docs/`

Contains system design, implementation, API examples, and this walkthrough.

Rationale:

- A deployable ML system needs human documentation, not only code.
- Documentation makes onboarding, audits, and handoff easier.

## 5. Python File-By-File Breakdown

### `src/iris_ml_service/train.py`

Purpose:

- Train the Iris classifier.
- Evaluate it.
- Create a model version.
- Write the model artifact and metadata.

Main functions:

- `build_pipeline()`
- `_feature_stats(...)`
- `_stable_version(...)`
- `train(...)`
- `parse_args()`
- `main()`

What happens inside:

1. Loads the Iris dataset from scikit-learn.
2. Defines clean feature names with centimeter units.
3. Splits the data into train and test sets using stratification.
4. Builds a pipeline:
   - `StandardScaler`
   - `LogisticRegression`
5. Runs 5-fold stratified cross-validation.
6. Fits the final model.
7. Calculates test accuracy and a classification report.
8. Creates metadata:
   - model version
   - timestamp
   - algorithm
   - dataset
   - scikit-learn version
   - feature names
   - target names
   - metrics
   - training feature statistics
9. Writes:
   - `models/iris_classifier.joblib`
   - `models/model-metadata.json`

Rationale:

- `StandardScaler + LogisticRegression` is appropriate for the Iris dataset:
  simple, fast, interpretable, and stable.
- The sklearn `Pipeline` prevents train-serve skew because preprocessing and
  prediction are saved together.
- The fixed random seed makes training reproducible.
- The metadata file makes the model auditable without loading Python objects.
- The stable model version gives traceability in every prediction response.

### `src/iris_ml_service/model.py`

Purpose:

- Load the saved model.
- Represent the model and metadata as typed Python objects.
- Run predictions.
- Generate lightweight explanations.

Important classes:

- `ModelBundle`
- `Prediction`
- `IrisModelService`

What happens inside:

- `ModelBundle` groups the trained model and its operational metadata.
- `Prediction` represents one prediction result.
- `IrisModelService.load(...)` reads the `.joblib` model bundle and optional
  metadata JSON.
- `metadata` returns the model facts exposed by the API.
- `predict(...)` converts a feature vector to a NumPy matrix, runs the sklearn
  pipeline, calculates probabilities, and adds a drift assessment.
- `explain(...)` uses the logistic regression coefficients and standardized
  feature values to estimate local feature contributions.

Rationale:

- Model logic is isolated from FastAPI, making it easier to test and reuse.
- The API layer should not know sklearn internals.
- Explanations are intentionally simple because the model is linear.
- Returning probabilities is more useful than only returning the winning class.

### `src/iris_ml_service/schemas.py`

Purpose:

- Define request and response schemas for the API.
- Validate input before it reaches the model.

Important schemas:

- `IrisFeatures`
- `BatchPredictionRequest`
- `PredictionResponse`
- `BatchPredictionResponse`
- `ExplanationResponse`
- `HealthResponse`

What happens inside:

- `PositiveCm` enforces values greater than `0` and less than or equal to `20`.
- `IrisFeatures` defines the four model inputs.
- `as_vector()` converts a validated request into the exact feature order
  expected by the model.
- Response models define the shape of prediction, batch, explanation, and
  health responses.

Rationale:

- The API contract lives in one file.
- Validation prevents malformed or unit-confused data from reaching the model.
- `as_vector()` centralizes feature ordering, which is critical in tabular ML.
- Pydantic schemas automatically power the FastAPI OpenAPI documentation.

Important note:

- The model expects features in this order:

```text
sepal_length_cm
sepal_width_cm
petal_length_cm
petal_width_cm
```

Changing this order without retraining or updating metadata can silently damage
predictions.

### `src/iris_ml_service/monitoring.py`

Purpose:

- Provide metrics and lightweight drift detection.

Important objects:

- `PREDICTION_COUNTER`
- `PREDICTION_LATENCY`
- `DRIFT_OUTLIER_COUNTER`
- `DriftAssessment`
- `DriftWindow`
- `assess_vector_drift(...)`

What happens inside:

- Prometheus counters track prediction volume and drift outliers.
- A Prometheus histogram tracks prediction latency.
- `DriftWindow` stores recent feature vectors in memory.
- `snapshot(...)` compares rolling live means with training means.
- `assess_vector_drift(...)` checks one feature vector against training
  statistics using z-scores.

Rationale:

- Observability is part of deployment, not an afterthought.
- The in-memory drift window keeps this demo infrastructure-light.
- For a real production system, these signals could feed Prometheus, Grafana,
  Evidently, WhyLabs, Arize, or a data warehouse.

### `src/iris_ml_service/settings.py`

Purpose:

- Centralize configuration.
- Read deployment settings from environment variables.

Important settings:

- `APP_ENV`
- `LOG_LEVEL`
- `MODEL_PATH`
- `MODEL_METADATA_PATH`
- `DRIFT_WINDOW_SIZE`
- `MAX_BATCH_SIZE`

Rationale:

- The same code can run locally, in CI, Docker, and Render.
- Configuration should change by environment variable, not by editing code.
- `Settings` is a frozen dataclass so runtime configuration is stable after
  startup.

### `src/iris_ml_service/main.py`

Purpose:

- Create the FastAPI backend.
- Load the model on startup.
- Define all HTTP endpoints.

Important entrypoints:

- `create_app(...)`
- exported `app = create_app()`

Endpoints:

- `GET /healthz`
- `GET /readyz`
- `GET /metadata`
- `POST /predict`
- `POST /predict-batch`
- `POST /explain`
- `GET /drift`
- `GET /metrics`

What happens at startup:

1. `Settings.from_env()` reads environment variables.
2. FastAPI lifespan loads the model from disk.
3. A `DriftWindow` is created using model feature names.
4. The app is ready to serve traffic.

What happens during prediction:

1. FastAPI receives JSON.
2. Pydantic validates the JSON into `IrisFeatures`.
3. `as_vector()` creates the feature vector in the correct order.
4. `IrisModelService.predict(...)` runs the sklearn model.
5. Metrics are updated.
6. The feature vector is appended to the drift window.
7. Response includes prediction, probabilities, model version, and drift signal.

Rationale:

- `create_app(...)` makes the app easy to test with temporary settings.
- The exported `app` keeps deployment simple for Uvicorn.
- The model is loaded once at startup, not on every request.
- Health, readiness, metadata, drift, and metrics endpoints make the service
  operable in cloud environments.

### `src/iris_ml_service/__init__.py`

Purpose:

- Marks `iris_ml_service` as a Python package.
- Exposes package version metadata.

Rationale:

- A package namespace is needed for imports like
  `iris_ml_service.main:app`.

## 6. Non-Python File-By-File Breakdown

### `pyproject.toml`

Purpose:

- Defines Python package metadata.
- Defines runtime dependencies.
- Defines development dependencies.
- Configures pytest and ruff.

Key dependencies:

- `fastapi`: web framework
- `uvicorn`: ASGI server
- `scikit-learn`: model training and inference
- `numpy`: numerical operations
- `joblib`: model artifact serialization
- `pydantic`: request and response validation
- `prometheus-client`: metrics endpoint

Rationale:

- `pyproject.toml` is the modern Python project configuration file.
- Keeping dependency ranges explicit improves reproducibility.

### `Dockerfile`

Purpose:

- Builds the production container image.

What happens inside:

1. Starts from `python:3.12-slim`.
2. Sets production-friendly Python environment variables.
3. Copies project source into `/app`.
4. Installs the Python package.
5. Trains the model during image build.
6. Changes file ownership to a non-root user.
7. Runs the app with Uvicorn.

Rationale:

- The deployed container contains code, dependencies, model, and metadata.
- Training during image build is acceptable here because Iris is tiny and
  deterministic.
- For larger models, replace build-time training with downloading a blessed
  artifact from a model registry.
- Running as non-root is a basic container security best practice.

### `render.yaml`

Purpose:

- Defines Render infrastructure as code.

What it provisions:

- One Docker-backed web service named `iris-mlops-api`.
- Free Render plan.
- Oregon region.
- Health check path `/healthz`.
- Production environment variables.

Important setting:

```yaml
autoDeploy: false
```

Rationale:

- Render should not deploy every push directly.
- GitHub Actions should run tests and smoke checks first.
- Only after CI passes should Render be triggered.

### `.github/workflows/ci-cd.yml`

Purpose:

- Automates quality checks, container verification, image publishing, and Render
  deployment.

Jobs:

1. `quality`
   - install dependencies
   - train model
   - lint code
   - run tests
   - upload model metadata

2. `container`
   - build Docker image
   - run container locally inside CI
   - wait for `/healthz`
   - smoke-test `/predict`
   - publish image to GitHub Container Registry on `main`

3. `deploy-render`
   - trigger Render deploy hook on `main`
   - skip deployment with a clear log if the secret is missing

Rationale:

- Unit tests alone do not prove a container starts.
- The smoke test proves the real image can boot and answer a request.
- Deployment is separated from quality checks but depends on them.

### `Makefile`

Purpose:

- Provides common local commands.

Commands:

- `make install`
- `make train`
- `make serve`
- `make test`
- `make lint`
- `make docker-build`
- `make docker-run`
- `make smoke`
- `make clean`

Rationale:

- Make targets reduce command memorization.
- They make local development closer to CI behavior.

### `scripts/healthcheck.py`

Purpose:

- Container healthcheck script.

What it does:

- Calls `http://127.0.0.1:$PORT/healthz`.
- Returns success if status code is `200`.

Rationale:

- Uses the Python standard library, so the container does not need `curl`.
- Keeps the Docker healthcheck portable and lightweight.

### `.env.example`

Purpose:

- Shows environment variables a developer or cloud platform can set.

Rationale:

- Documents configuration without committing secrets.
- Helps new developers create their own local `.env` file if needed.

### `.gitignore`

Purpose:

- Prevents generated files and local environment files from being committed.

Ignored examples:

- `.venv/`
- Python cache files
- generated model artifacts
- `.env`
- test and lint caches

Rationale:

- Keeps the repository source-focused and avoids committing local artifacts.

### `.dockerignore`

Purpose:

- Prevents unnecessary local files from entering Docker build context.

Rationale:

- Smaller Docker contexts build faster.
- Local secrets and caches should not be copied into images.

### `runtime.txt`

Purpose:

- Documents the intended Python runtime for Render/native Python tooling.

Rationale:

- Even though this app deploys with Docker, a runtime file helps readers and
  some platforms understand the intended Python version.

### `MODEL_CARD.md`

Purpose:

- Documents the model, intended use, evaluation, and limitations.

Rationale:

- MLOps should include model governance artifacts, even for a simple model.

### `README.md`

Purpose:

- Project entrypoint for quick start, architecture overview, and deployment.

Rationale:

- The README is the first document most developers and reviewers read.

## 7. How The Backend Works

This project is backend-first. The backend is a FastAPI service.

```mermaid
flowchart LR
    A["Client JSON request"] --> B["FastAPI route"]
    B --> C["Pydantic schema validation"]
    C --> D["Feature vector"]
    D --> E["IrisModelService"]
    E --> F["sklearn Pipeline"]
    F --> G["Prediction and probabilities"]
    G --> H["Metrics and drift update"]
    H --> I["JSON response"]
```

The backend handles:

- API routing
- request validation
- model loading
- inference
- batch inference
- explanations
- metrics
- drift monitoring
- health checks

## 8. Where Is The Frontend?

There is no separate frontend application in this repository.

The current user-facing interface is:

- FastAPI Swagger UI at `/docs`
- FastAPI ReDoc at `/redoc`
- JSON API endpoints

How frontend and backend come together today:

- FastAPI automatically generates an interactive browser UI from the backend
  schemas.
- The schemas in `schemas.py` define what the frontend/API client sees.
- A separate frontend can consume the backend using the OpenAPI contract.

If you later add a frontend, the clean architecture would be:

```text
frontend/
  React, Next.js, Streamlit, or Gradio app

backend/
  current FastAPI service

shared contract/
  OpenAPI schema generated by FastAPI
```

Recommended innovative frontend options:

- A small Next.js dashboard for prediction forms, drift visualization, and model
  metadata.
- A Streamlit demo for ML stakeholders.
- A Gradio interface for quick model demos.
- A dashboard page that plots live prediction counts from `/metrics` and drift
  values from `/drift`.

For production, keep frontend and backend loosely coupled:

- frontend sends HTTPS requests to `/predict`
- backend owns validation and inference
- backend exposes OpenAPI documentation
- frontend never loads the model directly

## 9. How Training, Serving, And Deployment Come Together

### Local Development Flow

```mermaid
flowchart LR
    A["make install"] --> B["install package and dev tools"]
    B --> C["make train"]
    C --> D["write model artifact"]
    D --> E["make serve"]
    E --> F["FastAPI app loads model"]
    F --> G["Developer tests /predict"]
```

Commands:

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
make train
make serve
```

### CI/CD Flow

```mermaid
flowchart TB
    A["Push or pull request"] --> B["GitHub Actions quality job"]
    B --> C["Train model"]
    C --> D["Lint"]
    D --> E["Pytest"]
    E --> F["Docker build"]
    F --> G["Run container"]
    G --> H["Health check"]
    H --> I["Smoke prediction"]
    I --> J["Publish image on main"]
    I --> K["Trigger Render hook on main"]
```

### Render Cloud Flow

```mermaid
flowchart LR
    A["GitHub repository"] --> B["Render Blueprint"]
    B --> C["Docker build"]
    C --> D["Train model in image"]
    D --> E["Start Uvicorn"]
    E --> F["/healthz passes"]
    F --> G["Service receives traffic"]
```

## 10. What You Need To Provide To Make It Work

### Local Machine

You need:

- Python 3.11 or newer
- pip
- Docker, if you want to test containers locally
- Git

Run:

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
make train
make test
make serve
```

### GitHub

You need:

- A GitHub account
- A GitHub repository
- This code pushed to the repository
- GitHub Actions enabled

Commands:

```bash
git branch -M main
git remote add origin git@github.com:<your-user>/<your-repo>.git
git push -u origin main
```

### Render

You need:

- A Render account
- GitHub connected to Render
- A Blueprint deployment created from this repository

Blueprint URL pattern:

```text
https://dashboard.render.com/blueprint/new?repo=https://github.com/<your-user>/<your-repo>
```

After the service is created:

1. Open the Render service settings.
2. Copy the deploy hook URL.
3. Add it to GitHub repository secrets as `RENDER_DEPLOY_HOOK_URL`.
4. Push to `main`.

### Required Secrets

Only one secret is needed for the current CI/CD flow:

```text
RENDER_DEPLOY_HOOK_URL
```

This secret belongs in GitHub repository settings, not in code.

### Environment Variables

Render sets these from `render.yaml`:

```text
APP_ENV=production
LOG_LEVEL=INFO
MODEL_PATH=/app/models/iris_classifier.joblib
MODEL_METADATA_PATH=/app/models/model-metadata.json
DRIFT_WINDOW_SIZE=128
MAX_BATCH_SIZE=64
```

You can override them locally if needed.

## 11. How To Read The Codebase Efficiently

Read in this order:

1. `README.md`
2. `docs/SYSTEM_DESIGN.md`
3. `src/iris_ml_service/train.py`
4. `src/iris_ml_service/model.py`
5. `src/iris_ml_service/schemas.py`
6. `src/iris_ml_service/main.py`
7. `src/iris_ml_service/monitoring.py`
8. `tests/test_training.py`
9. `tests/test_api.py`
10. `Dockerfile`
11. `.github/workflows/ci-cd.yml`
12. `render.yaml`

Why this order works:

- Start with the system goal.
- Understand how the model is created.
- Understand how the model is loaded.
- Understand the API contract.
- Understand runtime behavior.
- Understand tests.
- Understand deployment.

## 12. Request And Response Examples

### Single Prediction

Request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length_cm":5.1,"sepal_width_cm":3.5,"petal_length_cm":1.4,"petal_width_cm":0.2}'
```

Response shape:

```json
{
  "request_id": "uuid",
  "model_version": "iris-logreg-...",
  "species": "setosa",
  "class_id": 0,
  "probabilities": [
    {"species": "setosa", "probability": 0.97},
    {"species": "versicolor", "probability": 0.03},
    {"species": "virginica", "probability": 0.0}
  ],
  "drift": {
    "is_outlier": false,
    "max_abs_z_score": 1.2,
    "outlier_features": []
  }
}
```

### Health Check

```bash
curl http://127.0.0.1:8000/healthz
```

### Model Metadata

```bash
curl http://127.0.0.1:8000/metadata
```

### Drift Snapshot

```bash
curl http://127.0.0.1:8000/drift
```

## 13. Key Design Rationales

### Why FastAPI?

- Native request validation through Pydantic.
- Automatic OpenAPI docs.
- Simple deployment with Uvicorn.
- Good fit for ML inference APIs.

### Why Logistic Regression?

- Iris is small and clean.
- Logistic regression is interpretable.
- It supports probabilities.
- It works well with standardized features.

### Why Save Metadata Separately?

- Humans can inspect JSON.
- CI can upload metadata as an artifact.
- APIs can expose model information without unpacking arbitrary object details.

### Why Docker?

- Same runtime shape locally, in CI, and in cloud.
- Dependencies are isolated.
- Render can build and run the service consistently.

### Why Render?

- Git-backed deployment.
- Simple Blueprint infrastructure as code.
- Easy deploy hooks for GitHub Actions.
- Good fit for an educational but real cloud deployment.

### Why `autoDeploy: false`?

- A raw push should not automatically deploy production.
- CI must train, test, lint, build, run, and smoke-test first.
- The deploy hook makes GitHub Actions the release controller.

## 14. Current Limitations

- No separate frontend is implemented.
- Drift state is in memory and resets when the service restarts.
- The model is trained from a built-in dataset, not a versioned external data
  source.
- There is no model registry.
- There is no authentication on the API.
- There is no persistent prediction logging.
- There is no canary or blue-green deployment strategy yet.

These are acceptable for this reference project, but they are the next areas to
improve for production.

## 15. Innovative Next Steps

### Add A Frontend Dashboard

Build a lightweight dashboard with:

- prediction form
- probability bar chart
- model metadata panel
- drift table
- API health indicator

Recommended stack:

- Next.js for a polished web app
- Streamlit for a fast ML demo
- Gradio for model-centric interaction

### Add A Model Registry

Replace build-time training with:

- train in CI
- publish artifact to MLflow, S3, GCS, or Hugging Face Hub
- deploy only approved model versions
- load the model artifact at image build or startup

### Add Data And Prediction Logging

Store:

- request ID
- timestamp
- input features
- predicted species
- probabilities
- model version
- drift score

Use:

- Postgres
- BigQuery
- S3
- Snowflake
- ClickHouse

### Add Scheduled Retraining

Use:

- GitHub Actions scheduled workflow
- Prefect
- Airflow
- Dagster
- Render cron job

### Add Production Monitoring

Use:

- Prometheus and Grafana
- Render logs and metrics
- OpenTelemetry
- Sentry
- Evidently
- WhyLabs

## 16. Deployment Readiness Checklist

Local readiness:

- [ ] Create virtual environment.
- [ ] Install dependencies.
- [ ] Run `make train`.
- [ ] Run `make test`.
- [ ] Run `make serve`.
- [ ] Test `/predict`.
- [ ] Test `/healthz`.

GitHub readiness:

- [ ] Push code to `main`.
- [ ] Confirm GitHub Actions runs on pull requests.
- [ ] Confirm GitHub Actions runs on `main`.
- [ ] Confirm Docker smoke test passes.

Render readiness:

- [ ] Connect GitHub repository to Render.
- [ ] Create Blueprint from `render.yaml`.
- [ ] Confirm `/healthz` passes.
- [ ] Add `RENDER_DEPLOY_HOOK_URL` to GitHub secrets.
- [ ] Push to `main` and confirm CI triggers Render.

Operational readiness:

- [ ] Check `/metadata` after deploy.
- [ ] Check `/metrics` after traffic.
- [ ] Check `/drift` after several predictions.
- [ ] Review Render logs after deployment.
- [ ] Document rollback procedure.

## 17. One-Sentence Summary

This repository is a backend-first MLOps reference implementation where the
training code creates a versioned Iris model, the FastAPI service validates and
serves it, Docker packages it, GitHub Actions proves it works, and Render runs
it in the cloud after CI/CD approval.
