# Iris MLOps Pipeline

An end-to-end, reproducible Machine Learning Operations (MLOps) project for Iris species classification featuring **data and pipeline versioning with DVC**, **experiment tracking with MLflow**, **model evaluation**, **automated testing**, **CI/CD with GitHub Actions**, **Docker containerization**, and **REST API serving via FastAPI**.

---

## Architecture

```
  params.yaml
       │
       ├──► [1. prepare]  python -m src.create_dataset  ──► data/iris.csv
       │
       ├──► [2. train]    python -m src.train           ──► models/model.pkl + MLflow (mlflow.db / mlruns)
       │
       ├──► [3. evaluate] python -m src.evaluate        ──► reports/metrics.json + reports/confusion_matrix.csv
       │
       └──► [4. serve]    uvicorn src.api:app           ──► FastAPI (/health, /model-info, /predict, /predict/batch)
```

---

## Project Structure

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions CI: tests, DVC repro, inference check
├── src/
│   ├── __init__.py
│   ├── api.py                  # FastAPI inference service
│   ├── config.py               # YAML configuration loader (params.yaml)
│   ├── create_dataset.py       # Iris dataset generator
│   ├── data.py                 # Shared dataset loading & stratified splitting
│   ├── evaluate.py             # Evaluation metrics & confusion matrix reporter
│   ├── predict.py              # Inference helpers & CLI predictor
│   └── train.py                # RandomForest training & MLflow logging
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py        # End-to-end unit & integration test suite
├── .dockerignore
├── .dvcignore
├── .gitignore
├── Dockerfile
├── dvc.yaml                    # Reproducible DVC pipeline (prepare -> train -> evaluate)
├── params.yaml                 # Centralized data, model, evaluation, and MLflow config
├── requirements.txt            # Cross-platform Python dependencies (UTF-8)
└── README.md
```

---

## Quickstart

### 1. Create a virtual environment and install dependencies

```bash
python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Reproduce the full DVC pipeline

Run all stages (`prepare` -> `train` -> `evaluate`) with DVC:

```bash
dvc repro
```

Inspect tracked metrics and confusion matrix plots:

```bash
dvc metrics show
dvc plots show
```

Or run each stage manually with Python:

```bash
python -m src.create_dataset
python -m src.train
python -m src.evaluate
```

### 3. Inspect experiments in MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open `http://127.0.0.1:5000` in your browser to inspect parameters, metrics, model signatures, and logged model artifacts.

---

## Inference

### CLI Prediction

```bash
python -m src.predict \
  --sepal-length 5.1 \
  --sepal-width 3.5 \
  --petal-length 1.4 \
  --petal-width 0.2
```

### FastAPI Serving

Start the API server:

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

Interactive Swagger docs are available at `http://127.0.0.1:8000/docs`.

Example request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
  }'
```

Available endpoints:
- `GET /health` — Service health and model artifact status
- `GET /model-info` — Model metadata, feature schema, classes, and hyperparameters
- `POST /predict` — Single Iris sample prediction with class probabilities
- `POST /predict/batch` — Batch predictions (1–100 samples)

---

## Docker

Build and run the containerized prediction service:

```bash
docker build -t iris-mlops-api .
docker run -p 8000:8000 iris-mlops-api
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```
