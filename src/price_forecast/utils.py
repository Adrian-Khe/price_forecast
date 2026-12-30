from pathlib import Path

import pandas as pd
import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "config" / "config_template.yml"
MODELS_PATH = ROOT_DIR / "models"
RESULT_PATH = ROOT_DIR / "results"


def load_paths(config_path: Path = CONFIG_PATH) -> dict[str, dict[str, Path]]:
    """Read the paths section (grouped by train/test); resolved from the repo root."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as file:
        config = yaml.safe_load(file)

    paths = {}
    for group, files in config["paths"].items():
        paths[group] = {}
        for name, relative_path in files.items():
            paths[group][name] = ROOT_DIR / relative_path
    return paths


def get_target(df: pd.DataFrame, target: str, scale_by: str | None) -> pd.Series:
    """Target column, divided by the scale_by column when one is given."""
    if scale_by is None:
        return df[target]
    return df[target] / df[scale_by]


def split_train_valid(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on 2020-2023, validate on 2024; 2025 is kept for the final test."""
    data = data.loc[:"2024"]
    return data.loc[:"2023"], data.loc["2024"]
