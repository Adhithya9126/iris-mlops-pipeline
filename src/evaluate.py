"""Evaluate the trained Iris classifier and write DVC metrics and confusion matrix."""

import csv
import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import load_params
from src.data import TARGET_NAMES, load_and_split


def evaluate_model(params: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the saved model on the test split and persist reports."""
    _, X_test, _, y_test = load_and_split(params)

    model_path = Path(params["model"]["output_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    model = joblib.load(model_path)
    y_pred = model.predict(X_test)

    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_test, y_pred, average="macro")), 4),
        "recall_macro": round(float(recall_score(y_test, y_pred, average="macro")), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "test_samples": int(len(y_test)),
        "per_class": {},
    }

    report = classification_report(
        y_test, y_pred, target_names=TARGET_NAMES, output_dict=True, zero_division=0
    )
    for species in TARGET_NAMES:
        cls_stats = report[species]
        metrics["per_class"][species] = {
            "precision": round(float(cls_stats["precision"]), 4),
            "recall": round(float(cls_stats["recall"]), 4),
            "f1_score": round(float(cls_stats["f1-score"]), 4),
            "support": int(cls_stats["support"]),
        }

    eval_cfg = params["evaluation"]
    metrics_path = Path(eval_cfg["metrics_path"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(TARGET_NAMES))))
    cm_path = Path(eval_cfg["confusion_matrix_path"])
    cm_path.parent.mkdir(parents=True, exist_ok=True)
    with cm_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["actual", "predicted", "count"])
        for i, actual_name in enumerate(TARGET_NAMES):
            for j, pred_name in enumerate(TARGET_NAMES):
                writer.writerow([actual_name, pred_name, int(cm[i, j])])

    return metrics


def main() -> None:
    """CLI entry point using params.yaml configuration."""
    params = load_params()
    metrics = evaluate_model(params)
    print(
        f"Evaluation complete | accuracy={metrics['accuracy']:.4f} | "
        f"f1_macro={metrics['f1_macro']:.4f} | samples={metrics['test_samples']}"
    )


if __name__ == "__main__":
    main()
