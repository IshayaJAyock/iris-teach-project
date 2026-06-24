# Model Card: Iris Classifier

## Model Details

- Model type: scikit-learn pipeline
- Algorithm: `StandardScaler + LogisticRegression`
- Dataset: `sklearn.datasets.load_iris`
- Task: multiclass classification
- Classes: `setosa`, `versicolor`, `virginica`

## Intended Use

This model is intended as a deployment, CI/CD, and MLOps reference
implementation. It should not be used for real botanical decisions without
domain validation and a representative modern dataset.

## Features

- `sepal_length_cm`
- `sepal_width_cm`
- `petal_length_cm`
- `petal_width_cm`

## Evaluation

The training script reports:

- test accuracy
- 5-fold cross-validation mean accuracy
- 5-fold cross-validation standard deviation
- per-class precision, recall, and F1 score

Run:

```bash
make train
cat models/model-metadata.json
```

## Limitations

- Iris is a small, clean, historical dataset.
- The deployed drift detector is educational and in-memory.
- The model assumes centimeter inputs with the same semantics as the original dataset.

## Operational Requirements

- Validate every input payload.
- Monitor `/metrics` and `/drift`.
- Check `/metadata` after every deployment.
- Retrain through CI/CD, not manually on the production server.

