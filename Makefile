PYTHON ?= python3

.PHONY: install train serve test lint docker-build docker-run smoke clean

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

train:
	$(PYTHON) -m iris_ml_service.train \
		--model-path models/iris_classifier.joblib \
		--metadata-path models/model-metadata.json

serve: train
	$(PYTHON) -m uvicorn iris_ml_service.main:app --host 0.0.0.0 --port $${PORT:-8000} --reload

test: train
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .

docker-build:
	docker build -t iris-mlops-api:local .

docker-run: docker-build
	docker run --rm -p 8000:8000 --name iris-mlops-api iris-mlops-api:local

smoke:
	curl -sS http://127.0.0.1:$${PORT:-8000}/healthz
	curl -sS -X POST http://127.0.0.1:$${PORT:-8000}/predict \
		-H "Content-Type: application/json" \
		-d '{"sepal_length_cm":5.1,"sepal_width_cm":3.5,"petal_length_cm":1.4,"petal_width_cm":0.2}'

clean:
	rm -f models/iris_classifier.joblib models/model-metadata.json
