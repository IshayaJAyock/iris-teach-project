# Iris MLOps API (Teaching Purpose)

Production-style deployment of a machine learning model using the Iris dataset.

This project trains a deterministic scikit-learn classifier, packages it behind a
FastAPI inference service, validates it in GitHub Actions, builds a Docker image,
and deploys to Render only after CI passes.

## What Is Included

- Deterministic training pipeline using `StandardScaler + LogisticRegression`
- FastAPI service with `/predict`, `/predict-batch`, `/explain`, `/metadata`, `/drift`, `/healthz`, and `/metrics`
- Pydantic request validation to catch bad feature payloads before inference
- Model metadata, metrics, feature statistics, and stable model versioning
- Lightweight drift detection using training-set z-scores and a rolling live window
- Prometheus metrics endpoint for prediction counts and latency
- Dockerfile with non-root runtime user and build-time model training
- GitHub Actions CI/CD with lint, tests, Docker smoke test, GHCR publishing, and Render deploy hook
- Render Blueprint (`render.yaml`) for reproducible cloud infrastructure

## System Architecture

```mermaid
flowchart LR
    A["Developer pushes to GitHub"] --> B["GitHub Actions"]
    B --> C["Train model"]
    B --> D["Lint and tests"]
    B --> E["Docker build and smoke test"]
    E --> F["Publish image to GHCR"]
    E --> G["Trigger Render deploy hook"]
    G --> H["Render web service"]
    H --> I["FastAPI inference API"]
    I --> J["Model artifact"]
    I --> K["Prometheus metrics"]
    I --> L["Drift snapshot"]
```

## Local Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
make train
make test
make serve
```

Then call the API:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length_cm":5.1,"sepal_width_cm":3.5,"petal_length_cm":1.4,"petal_width_cm":0.2}'
```

Open API docs locally:

```text
http://127.0.0.1:8000/docs
```

## Docker

```bash
make docker-build
docker run --rm -p 8000:8000 iris-mlops-api:local
```

## Cloud Deployment On Render

1. Create a GitHub repository and push this project.
2. In Render, create a new Blueprint from the repository. The file `render.yaml` provisions the web service.
3. After the first service is created, copy the Render deploy hook URL.
4. Add it to GitHub as a repository secret named `RENDER_DEPLOY_HOOK_URL`.
5. Push to `main`. GitHub Actions will run quality gates and trigger Render only after they pass.

Blueprint deeplink format after pushing:

```text
https://dashboard.render.com/blueprint/new?repo=https://github.com/<your-user>/<your-repo>
```

## Repository Map

```text
src/iris_ml_service/train.py       Model training and packaging
src/iris_ml_service/main.py        FastAPI app factory and endpoints
src/iris_ml_service/model.py       Model loading, prediction, explanation
src/iris_ml_service/monitoring.py  Metrics and drift helpers
tests/                            Training and API tests
.github/workflows/ci-cd.yml       GitHub Actions CI/CD pipeline
render.yaml                       Render infrastructure as code
Dockerfile                        Production container build
docs/SYSTEM_DESIGN.md             Design and architecture rationale
docs/IMPLEMENTATION_GUIDE.md      Step-by-step implementation guide
docs/CODEBASE_WALKTHROUGH.md      File-by-file onboarding and deployment readiness guide
MODEL_CARD.md                     Model card and operational notes
```

## Important Design Choice

Render `autoDeploy` is set to `false`. That means a push to GitHub does not
directly deploy production. GitHub Actions is the release controller: it trains,
tests, builds, smoke-tests, and only then calls the Render deploy hook.
