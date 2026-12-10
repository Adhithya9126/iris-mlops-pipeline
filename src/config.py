"""Configuration loader for pipeline parameters."""

from pathlib import Path
from typing import Any

import yaml

DEFAULT_PARAMS_PATH = Path("params.yaml")


def load_params(params_path: str | Path = DEFAULT_PARAMS_PATH) -> dict[str, Any]:
    """Load pipeline configuration from a YAML file."""
    path = Path(params_path)
    if not path.exists():
        raise FileNotFoundError(f"Parameters file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    if not isinstance(params, dict):
        raise ValueError(f"Invalid parameters structure in {path}")
    return params
