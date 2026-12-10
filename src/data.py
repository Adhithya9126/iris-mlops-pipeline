"""Shared dataset loading, schema constants, and train/test splitting."""

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS: list[str] = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]
TARGET_COLUMN: str = "target"
TARGET_NAMES: list[str] = ["setosa", "versicolor", "virginica"]


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load and validate the Iris dataset from CSV."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    expected_columns = [*FEATURE_COLUMNS, TARGET_COLUMN]
    missing = [col for col in expected_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    return df


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a stratified train/test split on the Iris dataset."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def load_and_split(
    params: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load dataset and return deterministic stratified splits from params."""
    data_cfg = params["data"]
    df = load_dataset(data_cfg["raw_path"])
    return split_dataset(
        df,
        test_size=float(data_cfg["test_size"]),
        random_state=int(data_cfg["random_state"]),
    )
