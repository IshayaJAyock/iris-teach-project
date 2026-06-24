FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    MODEL_PATH=/app/models/iris_classifier.joblib \
    MODEL_METADATA_PATH=/app/models/model-metadata.json

WORKDIR /app

RUN useradd --create-home --shell /usr/sbin/nologin appuser

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY models ./models

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && python -m iris_ml_service.train \
        --model-path "$MODEL_PATH" \
        --metadata-path "$MODEL_METADATA_PATH" \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python scripts/healthcheck.py

CMD ["sh", "-c", "uvicorn iris_ml_service.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

