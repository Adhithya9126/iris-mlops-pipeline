"""FastAPI inference service for the trained Iris Random Forest model."""

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import load_params
from src.data import FEATURE_COLUMNS, TARGET_NAMES
from src.predict import load_model, predict_batch, predict_sample

app = FastAPI(
    title="Iris MLOps Pipeline API",
    description="Serve Iris species predictions from the DVC/MLflow-tracked Random Forest model.",
    version="1.0.0",
)


class IrisFeatures(BaseModel):
    """Input schema for a single Iris flower measurement."""

    sepal_length: float = Field(..., gt=0, description="Sepal length in cm", examples=[5.1])
    sepal_width: float = Field(..., gt=0, description="Sepal width in cm", examples=[3.5])
    petal_length: float = Field(..., gt=0, description="Petal length in cm", examples=[1.4])
    petal_width: float = Field(..., gt=0, description="Petal width in cm", examples=[0.2])

    def to_vector(self) -> list[float]:
        """Convert schema fields into ordered model input features."""
        return [self.sepal_length, self.sepal_width, self.petal_length, self.petal_width]


class BatchPredictionRequest(BaseModel):
    """Input schema for batch Iris predictions."""

    samples: list[IrisFeatures] = Field(..., min_length=1, max_length=100)


class PredictionResponse(BaseModel):
    """Prediction response with species name and class probabilities."""

    predicted_class_id: int
    predicted_species: str
    probabilities: dict[str, float]


def _get_model_or_503() -> Any:
    """Resolve the model from app state or disk, returning HTTP 503 if unavailable."""
    model = getattr(app.state, "model", None)
    if model is not None:
        return model
    try:
        model = load_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    app.state.model = model
    return model


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return service health and whether the model artifact is present."""
    params = load_params()
    model_path = Path(params["model"]["output_path"])
    return {
        "status": "ok",
        "model_loaded": getattr(app.state, "model", None) is not None,
        "model_artifact_exists": model_path.exists(),
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Return model metadata and expected feature schema."""
    params = load_params()
    return {
        "experiment_name": params["mlflow"]["experiment_name"],
        "model_type": "RandomForestClassifier",
        "features": FEATURE_COLUMNS,
        "classes": TARGET_NAMES,
        "hyperparameters": {
            "n_estimators": params["model"]["n_estimators"],
            "max_depth": params["model"]["max_depth"],
            "min_samples_split": params["model"]["min_samples_split"],
        },
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: IrisFeatures) -> dict[str, Any]:
    """Predict the Iris species for a single measurement."""
    model = _get_model_or_503()
    return predict_sample(model, payload.to_vector())


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_many(payload: BatchPredictionRequest) -> list[dict[str, Any]]:
    """Predict Iris species for a batch of measurements."""
    model = _get_model_or_503()
    rows = [sample.to_vector() for sample in payload.samples]
    return predict_batch(model, rows)
