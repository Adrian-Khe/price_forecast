from pathlib import Path

import pandas as pd
import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "config" / "config_template.yml"


def load_paths(config_path: Path = CONFIG_PATH) -> dict[str, Path]:
    """Read the paths section; relative paths are resolved from the repo root."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as file:
        config = yaml.safe_load(file)

    paths = {}
    for name, value in config["paths"].items():
        paths[name] = ROOT_DIR / value
    return paths


def get_target(df: pd.DataFrame, target: str, scale_by: str | None) -> pd.Series:
    """Target column, divided by the scale_by column when one is given."""
    if scale_by is None:
        return df[target]
    return df[target] / df[scale_by]
