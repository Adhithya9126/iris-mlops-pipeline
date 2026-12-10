"""Generate and save the Iris dataset for the MLOps pipeline."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_iris

from src.config import load_params


def create_iris_dataset(output_path: str | Path = "data/iris.csv") -> pd.DataFrame:
    """Load the Iris dataset from scikit-learn and save it as CSV."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target
    df.to_csv(output, index=False)
    return df


def main() -> None:
    """CLI entry point using params.yaml configuration."""
    params = load_params()
    raw_path = params["data"]["raw_path"]
    df = create_iris_dataset(raw_path)
    print(f"Saved dataset to {raw_path} with shape {df.shape}")


if __name__ == "__main__":
    main()
