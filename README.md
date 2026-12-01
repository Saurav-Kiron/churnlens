# ChurnLens

[![Validate ML pipeline](https://github.com/Saurav-Kiron/churnlens/actions/workflows/ci.yml/badge.svg)](https://github.com/Saurav-Kiron/churnlens/actions/workflows/ci.yml)

A reproducible machine learning project that predicts churn on IBM's fictional Telco customer sample. It compares supervised models, chooses a decision threshold without reading test labels, and serves predictions through a validated FastAPI endpoint.

## Architecture

```mermaid
flowchart LR
    A[IBM Telco sample] --> B[Schema validation and cleaning]
    B --> C[Stratified 60/20/20 split]
    C --> D[Train: preprocessing and 3-fold model search]
    D --> E[Selected fitted pipeline]
    C --> F[Validation: F2 threshold selection]
    E --> F
    E --> G[Test: held-out evaluation]
    F --> G
    G --> H[Metrics and diagnostic plots]
    E --> I[Persisted model and preprocessing]
    F --> I
    I --> J[FastAPI input validation and inference]
```

## What this demonstrates

- Python, pandas, NumPy, and scikit-learn for tabular classification.
- Missing-value treatment, numeric scaling, and categorical encoding inside a persisted pipeline.
- Dummy baseline, logistic regression, and random forest comparison.
- Stratified train/validation/test partitions and train-only cross-validation.
- Average precision, ROC-AUC, precision, recall, F1/F2, Brier score, and confusion matrices.
- Validation-only threshold selection, feature permutation importance, and inference validation.
- pytest coverage and a GitHub Actions workflow for reproducible training and checks.

## Run locally

Use Python 3.13 and run these commands from this directory in PowerShell:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
.venv/Scripts/python.exe -m churnlens.download
.venv/Scripts/python.exe -m churnlens.train
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m uvicorn churnlens.api:app --host 127.0.0.1 --port 8002
```

Open `http://127.0.0.1:8002/docs` for the interactive API. `GET /health` reports model readiness, `GET /model` returns model provenance and evaluation, and `POST /predict` returns the model score and thresholded prediction. Training runs locally on CPU; no paid service or API key is needed. First setup needs internet for packages and sample data.

For a sample request, use [examples/customer.json](examples/customer.json). In PowerShell:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8002/predict -Method Post -ContentType application/json -Body (Get-Content examples/customer.json -Raw)
```

## Evaluation design

Recorded local run on 7,043 rows: random forest selected, test ROC-AUC **0.8441**, average precision **0.6519** (dummy baseline **0.2654**). At the validation-selected threshold of **0.16**, test recall is **91.4%**, precision **43.6%**, and F2 **0.7497**. This catches 342 of 374 churners while flagging 443 retained customers. The high recall comes with many false positives; it is not a claim of 91.4% accuracy. See `reports/metrics.json` for full provenance.

The split uses seed 42: 60% train, 20% validation, and 20% test, stratified by churn. Customer IDs are unique and excluded from model inputs. The target is excluded from predictors. Three-fold stratified CV on training data ranks models by average precision. Preprocessing is learned separately inside each fold. The winner is refitted on training rows only; validation rows choose the threshold maximizing F2 on a fixed grid. F2 emphasizes recall, with an explicit cost in false positives. This is an educational choice, not a business-approved cost function.

The saved estimator stays fitted on training rows only, so its API behavior matches the reported test evaluation. We do not retrain on the held-out test set. The test set is used for final metrics and post-hoc permutation diagnostics, not model or threshold selection. Average precision is reported by its exact definition; it is not labeled trapezoidal PR-AUC.

Reports include `metrics.json`, `splits.csv`, `importance.csv`, `training_profile.csv`, and `evaluation.png`. Training produces the ignored `artifacts/model.joblib`; regenerate it rather than downloading an untrusted serialized estimator. The source data file hash and runtime versions are recorded in the report. The [dataset note](data/README.md) links the original IBM source and terms.

![Held-out ROC, precision-recall, and confusion matrix](reports/evaluation.png)

| Held-out measure | Selected random forest | Prior-probability baseline |
| --- | ---: | ---: |
| ROC-AUC | 0.8441 | 0.5000 |
| Average precision | 0.6519 | 0.2654 |
| Brier score (lower is better) | 0.1362 | 0.1950 |

The model and threshold are selected before final test evaluation. See [recorded verification](docs/VERIFICATION.md) for local evidence; the linked Actions run records verification on GitHub.

## API example

The request schema describes all 19 input features and rejects unsupported categories, negative numeric values, inconsistent service combinations, and unexpected fields such as the target label. Missing `TotalCharges` is imputed using the training median. The endpoint returns:

```json
{
  "churn_probability": 0.42,
  "predicted_churn": true,
  "threshold": 0.16,
  "model": "random_forest",
  "dataset": "IBM Telco sample; probability is a model estimate, not a guaranteed outcome"
}
```

The probability above illustrates the response format, not a recorded prediction for the example customer.

## Automated verification

`python -m pytest -q` checks partition isolation and reproducibility, training-only imputation, unseen-category handling, serialization consistency, inference equivalence, invalid requests, and missing-model readiness. GitHub Actions installs dependencies, downloads and validates the sample, trains the model, runs the checks, and uploads evaluation reports.

For Linux or macOS, activate the virtual environment using `source .venv/bin/activate`, then run the same `python -m churnlens.download`, `python -m churnlens.train`, `python -m pytest -q`, and `python -m uvicorn churnlens.api:app --host 127.0.0.1 --port 8002` commands.

## Project map

| File | Responsibility |
| --- | --- |
| `churnlens/data.py` | Dataset schema, cleaning, feature list, split logic |
| `churnlens/train.py` | Pipelines, CV, threshold selection, evaluation and artifact |
| `churnlens/api.py` | Request validation, readiness and inference |
| `tests/test_project.py` | Partition isolation, preprocessing, serialization and API checks |
| `reports/metrics.json` | Recorded local results and provenance |
| `docs/STUDY_GUIDE.md` | Concepts and interview preparation |

## Limits

This is a local portfolio implementation on a static fictional sample, not a deployed customer retention service. The dataset has no timestamps or explicit future horizon, so the random test split does not establish prospective performance. An observed feature association is not evidence that changing the feature will prevent churn. Permutation importance measures model reliance, not causality. No financial impact, production monitoring, or real customer integration has been demonstrated. The sample includes demographic attributes; deployment would require an appropriate feature and subgroup review.

## Author

[K Saurav Kiron](https://github.com/Saurav-Kiron). Personal portfolio project demonstrating reproducible classification and local inference.
