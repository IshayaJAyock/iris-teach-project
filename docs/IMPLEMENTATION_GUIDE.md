# Implementation Guide

This guide walks from system design to deployment implementation. Each step
includes the implementation, comments, and rationale.

## Step 1: Define The Service Boundary

Implementation:

- Use a stateless HTTP API.
- Package the model artifact inside the Docker image.
- Expose health, readiness, metadata, metrics, prediction, batch prediction,
  explanation, and drift endpoints.

Comments:

- The service does not need a database because Iris inference is stateless.
- The model artifact is immutable once the image is built.

Rationale:

- Stateless services are easier to deploy, scale, roll back, and reason about.
- The container becomes the release unit: code, dependencies, and model move
  together.

## Step 2: Build A Reproducible Training Pipeline

Implementation:

```bash
python -m iris_ml_service.train \
  --model-path models/iris_classifier.joblib \
  --metadata-path models/model-metadata.json
```

Key code:

- `load_iris()` provides the dataset.
- `train_test_split(..., stratify=target)` preserves class balance.
- `StratifiedKFold` gives stable cross-validation.
- `Pipeline([StandardScaler(), LogisticRegression()])` keeps preprocessing and
  inference behavior consistent.
- `joblib.dump(...)` writes the model bundle.

Comments:

- The train/test split and cross-validation use a fixed random seed.
- Metadata is written separately as JSON so humans and CI can inspect it without
  loading Python objects.

Rationale:

- Determinism is an MLOps best practice. It helps CI distinguish real
  regressions from random training noise.
- A sklearn `Pipeline` prevents train/serve skew.

## Step 3: Add Model Metadata And Versioning

Implementation:

Metadata includes:

- model version
- training timestamp
- algorithm
- dataset name
- sklearn version
- feature names
- target names
- evaluation metrics
- training feature statistics

Comments:

- The model version is a stable hash of the data, metrics, and sklearn version.
- Every prediction response includes `model_version`.

Rationale:

- Traceability matters after deployment. If a user reports a bad prediction, the
  response tells you exactly which model produced it.

## Step 4: Serve With FastAPI

Implementation:

```bash
uvicorn iris_ml_service.main:app --host 0.0.0.0 --port ${PORT:-8000}
```

Endpoints:

- `POST /predict`
- `POST /predict-batch`
- `POST /explain`
- `GET /metadata`
- `GET /drift`
- `GET /metrics`
- `GET /healthz`
- `GET /readyz`

Comments:

- The app is created through `create_app(...)`, which makes tests able to supply
  temporary model paths.
- The default exported `app` still works with Uvicorn and cloud platforms.

Rationale:

- App factories are a clean pattern for testability and deployment flexibility.
- FastAPI provides OpenAPI docs, typed validation, and simple async-compatible
  serving.

## Step 5: Validate Inputs

Implementation:

Feature schema:

```json
{
  "sepal_length_cm": 5.1,
  "sepal_width_cm": 3.5,
  "petal_length_cm": 1.4,
  "petal_width_cm": 0.2
}
```

Comments:

- Each feature must be positive.
- Each feature must be less than or equal to 20 cm.
- The API accepts clear centimeter-based field names.

Rationale:

- Validation protects the model from malformed requests and catches unit errors.
- The API contract is explicit and self-documenting through OpenAPI.

## Step 6: Add Observability

Implementation:

Metrics exposed at `/metrics`:

- `iris_predictions_total{species=...}`
- `iris_prediction_latency_seconds`
- `iris_drift_outliers_total`

Comments:

- Prediction latency is recorded around the actual model call.
- Prediction counts are labeled by predicted species.

Rationale:

- Metrics let you answer operational questions: is traffic arriving, is latency
  changing, and are predictions shifting?

## Step 7: Add Drift Signals

Implementation:

- Per-request z-score drift is returned in `/predict`.
- Rolling traffic summaries are exposed through `/drift`.

Comments:

- A single feature beyond three standard deviations is flagged as an outlier.
- The rolling window size is controlled by `DRIFT_WINDOW_SIZE`.

Rationale:

- For a small demo, in-memory drift is enough to teach the pattern.
- For production, the same signals should be persisted and alerted on.

## Step 8: Containerize The Service

Implementation:

```bash
docker build -t iris-mlops-api:local .
docker run --rm -p 8000:8000 iris-mlops-api:local
```

Dockerfile behavior:

- installs the Python package
- trains the model during build
- writes the artifact to `/app/models`
- switches to a non-root user
- starts Uvicorn on `$PORT`

Comments:

- Build-time training is acceptable here because Iris is tiny and deterministic.
- For a large model, CI would download a blessed artifact from a model registry.

Rationale:

- The same image tested in CI is the image shape deployed to cloud.
- Running as non-root is a basic container security practice.

## Step 9: Add CI/CD With GitHub Actions

Implementation:

Workflow file: `.github/workflows/ci-cd.yml`

Stages:

1. train, lint, test
2. build and smoke-test Docker image
3. publish image to GHCR on `main`
4. trigger Render deploy hook on `main`

Comments:

- Pull requests run quality and container checks.
- Production deployment only happens on pushes to `main`.
- If `RENDER_DEPLOY_HOOK_URL` is missing, deployment is skipped with a clear log.

Rationale:

- CI should prove both Python code and the production container work.
- CD should happen after gates pass, not immediately after every git push.

## Step 10: Provision Cloud Infrastructure With Render

Implementation:

`render.yaml` defines one web service:

```yaml
services:
  - type: web
    name: iris-mlops-api
    runtime: docker
    plan: free
    autoDeploy: false
    healthCheckPath: /healthz
```

Comments:

- `autoDeploy: false` makes GitHub Actions the deployment controller.
- Render still builds and runs the service from the repository Dockerfile.

Rationale:

- Infrastructure as code makes the cloud setup reproducible.
- CI-controlled deployment prevents broken code from bypassing the quality gate.

## Step 11: Configure GitHub And Render

Implementation:

```bash
git remote add origin git@github.com:<your-user>/<your-repo>.git
git push -u origin main
```

Then:

1. Open `https://dashboard.render.com/blueprint/new?repo=https://github.com/<your-user>/<your-repo>`.
2. Apply the Blueprint.
3. Copy the Render deploy hook URL from the service settings.
4. Add it to GitHub repository secrets as `RENDER_DEPLOY_HOOK_URL`.
5. Push to `main` again to test the full CI/CD flow.

Comments:

- Render must be able to read `render.yaml` from the pushed repository.
- The deploy hook is a secret and must never be committed.

Rationale:

- This keeps credentials in GitHub Secrets and infrastructure in version control.

## Step 12: Operate The Deployment

Implementation:

Health check:

```bash
curl https://<render-service-url>/healthz
```

Prediction:

```bash
curl -X POST https://<render-service-url>/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length_cm":6.2,"sepal_width_cm":3.4,"petal_length_cm":5.4,"petal_width_cm":2.3}'
```

Monitoring:

```bash
curl https://<render-service-url>/metrics
curl https://<render-service-url>/drift
```

Comments:

- Watch Render logs after each deployment.
- Compare `/metadata` before and after releases.

Rationale:

- Operational checks close the loop. A deployment is not complete until the
  running service is verified.

