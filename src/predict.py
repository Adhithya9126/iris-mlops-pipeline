"""Inference utilities and CLI for Iris species prediction."""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import load_params
from src.data import FEATURE_COLUMNS, TARGET_NAMES


def load_model(model_path: str | Path | None = None) -> Any:
    """Load a persisted scikit-learn model from disk."""
    if model_path is None:
        params = load_params()
        path = Path(params["model"]["output_path"])
    else:
        path = Path(model_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found at '{path}'. Run 'python -m src.train' or 'dvc repro' first."
        )
    return joblib.load(path)


def _to_feature_dataframe(rows: Sequence[Sequence[float]]) -> pd.DataFrame:
    """Convert raw numeric feature rows into a column-aligned DataFrame."""
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def predict_batch(model: Any, rows: Sequence[Sequence[float]]) -> list[dict[str, Any]]:
    """Run batch predictions and return class IDs, species names, and probabilities."""
    if not rows:
        return []

    df = _to_feature_dataframe(rows)
    class_ids = model.predict(df)
    probabilities = model.predict_proba(df) if hasattr(model, "predict_proba") else None

    results: list[dict[str, Any]] = []
    for idx, raw_class_id in enumerate(class_ids):
        class_id = int(raw_class_id)
        prob_map: dict[str, float] = {}
        if probabilities is not None:
            prob_map = {
                TARGET_NAMES[i]: round(float(probabilities[idx][i]), 4)
                for i in range(len(TARGET_NAMES))
            }
        results.append(
            {
                "predicted_class_id": class_id,
                "predicted_species": TARGET_NAMES[class_id],
                "probabilities": prob_map,
            }
        )
    return results


def predict_sample(model: Any, features: Sequence[float]) -> dict[str, Any]:
    """Predict the Iris species for a single 4-feature sample."""
    if len(features) != len(FEATURE_COLUMNS):
        raise ValueError(
            f"Expected {len(FEATURE_COLUMNS)} features {FEATURE_COLUMNS}, got {len(features)}."
        )
    return predict_batch(model, [features])[0]


def main() -> None:
    """CLI entry point for single-sample inference."""
    parser = argparse.ArgumentParser(description="Predict Iris flower species.")
    parser.add_argument("--sepal-length", type=float, required=True, help="Sepal length (cm)")
    parser.add_argument("--sepal-width", type=float, required=True, help="Sepal width (cm)")
    parser.add_argument("--petal-length", type=float, required=True, help="Petal length (cm)")
    parser.add_argument("--petal-width", type=float, required=True, help="Petal width (cm)")
    parser.add_argument("--model-path", type=str, default=None, help="Optional model path")
    args = parser.parse_args()

    model = load_model(args.model_path)
    prediction = predict_sample(
        model,
        [args.sepal_length, args.sepal_width, args.petal_length, args.petal_width],
    )
    print(prediction)


if __name__ == "__main__":
    main()
