# API Examples

## Health

```bash
curl http://127.0.0.1:8000/healthz
```

## Metadata

```bash
curl http://127.0.0.1:8000/metadata
```

## Predict Setosa

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length_cm":5.1,"sepal_width_cm":3.5,"petal_length_cm":1.4,"petal_width_cm":0.2}'
```

## Predict Virginica

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length_cm":6.2,"sepal_width_cm":3.4,"petal_length_cm":5.4,"petal_width_cm":2.3}'
```

## Batch Predict

```bash
curl -X POST http://127.0.0.1:8000/predict-batch \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {"sepal_length_cm":5.1,"sepal_width_cm":3.5,"petal_length_cm":1.4,"petal_width_cm":0.2},
      {"sepal_length_cm":6.2,"sepal_width_cm":3.4,"petal_length_cm":5.4,"petal_width_cm":2.3}
    ]
  }'
```

## Explain

```bash
curl -X POST http://127.0.0.1:8000/explain \
  -H "Content-Type: application/json" \
  -d '{"sepal_length_cm":6.2,"sepal_width_cm":3.4,"petal_length_cm":5.4,"petal_width_cm":2.3}'
```

## Drift

```bash
curl http://127.0.0.1:8000/drift
```

## Metrics

```bash
curl http://127.0.0.1:8000/metrics
```

