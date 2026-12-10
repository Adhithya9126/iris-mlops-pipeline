"""End-to-end unit and integration tests for the Iris MLOps pipeline."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import ValidationError

from src.api import (
    BatchPredictionRequest,
    IrisFeatures,
    app,
    health_check,
    model_info,
    predict,
    predict_many,
)
from src.config import load_params
from src.create_dataset import create_iris_dataset
from src.data import FEATURE_COLUMNS, TARGET_NAMES, load_and_split, load_dataset
from src.evaluate import evaluate_model
from src.predict import load_model, predict_batch, predict_sample
from src.train import train_model


class TestIrisMLOpsPipeline(unittest.TestCase):
    """Verify dataset creation, training, evaluation, prediction, and API handlers."""

    def test_load_params(self) -> None:
        params = load_params("params.yaml")
        self.assertIn("data", params)
        self.assertIn("model", params)
        self.assertIn("evaluation", params)
        self.assertIn("mlflow", params)

    def test_full_pipeline_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            root = Path(tmp_dir)
            csv_path = root / "data" / "iris.csv"
            model_path = root / "models" / "model.pkl"
            metrics_path = root / "reports" / "metrics.json"
            cm_path = root / "reports" / "confusion_matrix.csv"
            mlflow_db = root / "mlflow.db"

            params = {
                "data": {
                    "raw_path": str(csv_path),
                    "test_size": 0.2,
                    "random_state": 42,
                },
                "model": {
                    "n_estimators": 25,
                    "max_depth": 5,
                    "min_samples_split": 2,
                    "random_state": 42,
                    "output_path": str(model_path),
                },
                "evaluation": {
                    "metrics_path": str(metrics_path),
                    "confusion_matrix_path": str(cm_path),
                },
                "mlflow": {
                    "experiment_name": "Iris Test Experiment",
                    "tracking_uri": f"sqlite:///{mlflow_db.as_posix()}",
                },
            }

            df = create_iris_dataset(csv_path)
            self.assertEqual(df.shape, (150, 5))
            self.assertTrue(csv_path.exists())

            loaded = load_dataset(csv_path)
            self.assertListEqual(list(loaded.columns), [*FEATURE_COLUMNS, "target"])

            X_train, X_test, y_train, y_test = load_and_split(params)
            self.assertEqual(len(X_train), 120)
            self.assertEqual(len(X_test), 30)
            self.assertEqual(len(y_train), 120)
            self.assertEqual(len(y_test), 30)

            train_res = train_model(params)
            self.assertTrue(model_path.exists())
            self.assertGreaterEqual(train_res["test_accuracy"], 0.9)

            metrics = evaluate_model(params)
            self.assertTrue(metrics_path.exists())
            self.assertTrue(cm_path.exists())
            self.assertGreaterEqual(metrics["accuracy"], 0.9)
            saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_metrics["test_samples"], 30)
            self.assertEqual(set(saved_metrics["per_class"].keys()), set(TARGET_NAMES))

            model = load_model(model_path)
            single = predict_sample(model, [5.1, 3.5, 1.4, 0.2])
            self.assertEqual(single["predicted_species"], "setosa")
            self.assertAlmostEqual(sum(single["probabilities"].values()), 1.0, places=2)

            batch = predict_batch(
                model,
                [
                    [5.1, 3.5, 1.4, 0.2],
                    [6.7, 3.0, 5.2, 2.3],
                ],
            )
            self.assertEqual(len(batch), 2)
            self.assertEqual(batch[0]["predicted_species"], "setosa")
            self.assertEqual(batch[1]["predicted_species"], "virginica")

            # Verify FastAPI endpoint handlers using the trained model
            previous_model = getattr(app.state, "model", None)
            try:
                app.state.model = model
                health = health_check()
                self.assertEqual(health["status"], "ok")
                self.assertTrue(health["model_loaded"])

                info = model_info()
                self.assertEqual(info["model_type"], "RandomForestClassifier")
                self.assertEqual(info["classes"], TARGET_NAMES)

                pred_resp = predict(
                    IrisFeatures(
                        sepal_length=5.1,
                        sepal_width=3.5,
                        petal_length=1.4,
                        petal_width=0.2,
                    )
                )
                self.assertEqual(pred_resp["predicted_species"], "setosa")

                batch_resp = predict_many(
                    BatchPredictionRequest(
                        samples=[
                            IrisFeatures(
                                sepal_length=5.1,
                                sepal_width=3.5,
                                petal_length=1.4,
                                petal_width=0.2,
                            ),
                            IrisFeatures(
                                sepal_length=6.0,
                                sepal_width=2.9,
                                petal_length=4.5,
                                petal_width=1.5,
                            ),
                        ]
                    )
                )
                self.assertEqual(len(batch_resp), 2)
            finally:
                app.state.model = previous_model

    def test_predict_sample_invalid_feature_count(self) -> None:
        with self.assertRaises(ValueError):
            predict_sample(object(), [5.1, 3.5])

    def test_api_schema_rejects_non_positive_values(self) -> None:
        with self.assertRaises(ValidationError):
            IrisFeatures(
                sepal_length=-1.0,
                sepal_width=3.5,
                petal_length=1.4,
                petal_width=0.2,
            )

    def test_load_model_missing_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_model("models/does_not_exist.pkl")

    def test_api_missing_model_returns_503(self) -> None:
        previous_model = getattr(app.state, "model", None)
        app.state.model = None
        try:
            with patch("src.api.load_model", side_effect=FileNotFoundError("missing")):
                with self.assertRaises(HTTPException) as ctx:
                    predict(
                        IrisFeatures(
                            sepal_length=5.1,
                            sepal_width=3.5,
                            petal_length=1.4,
                            petal_width=0.2,
                        )
                    )
                self.assertEqual(ctx.exception.status_code, 503)
        finally:
            app.state.model = previous_model


if __name__ == "__main__":
    unittest.main()
