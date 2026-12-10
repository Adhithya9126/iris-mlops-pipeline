"""Train the Random Forest Iris classifier and log runs to MLflow."""

from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from src.config import load_params
from src.data import load_and_split


def train_model(params: dict[str, Any]) -> dict[str, Any]:
    """Train a RandomForestClassifier, log to MLflow, and persist the model."""
    X_train, X_test, y_train, y_test = load_and_split(params)

    model_cfg = params["model"]
    mlflow_cfg = params["mlflow"]

    n_estimators = int(model_cfg["n_estimators"])
    max_depth = model_cfg.get("max_depth")
    min_samples_split = int(model_cfg.get("min_samples_split", 2))
    random_state = int(model_cfg["random_state"])
    output_path = Path(model_cfg["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    with mlflow.start_run() as run:
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
        )
        model.fit(X_train, y_train)

        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        train_accuracy = float(accuracy_score(y_train, train_pred))
        test_accuracy = float(accuracy_score(y_test, test_pred))
        test_f1_macro = float(f1_score(y_test, test_pred, average="macro"))

        mlflow.log_params(
            {
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "min_samples_split": min_samples_split,
                "random_state": random_state,
                "test_size": params["data"]["test_size"],
            }
        )
        mlflow.log_metrics(
            {
                "train_accuracy": train_accuracy,
                "test_accuracy": test_accuracy,
                "test_f1_macro": test_f1_macro,
            }
        )

        signature = infer_signature(X_train, train_pred)
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=X_train.iloc[:3],
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        joblib.dump(model, output_path)

        return {
            "run_id": run.info.run_id,
            "model_path": str(output_path),
            "train_accuracy": train_accuracy,
            "test_accuracy": test_accuracy,
            "test_f1_macro": test_f1_macro,
        }


def main() -> None:
    """CLI entry point using params.yaml configuration."""
    params = load_params()
    result = train_model(params)
    print(
        f"Training complete (run_id={result['run_id']}) | "
        f"test_accuracy={result['test_accuracy']:.4f} | "
        f"test_f1_macro={result['test_f1_macro']:.4f} | "
        f"saved={result['model_path']}"
    )


if __name__ == "__main__":
    main()
