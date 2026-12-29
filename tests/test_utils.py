import pandas as pd

from price_forecast.utils import ROOT_DIR, get_target, load_paths, split_train_valid

CONFIG = """paths:
  train:
    weather_train: data/weather.parquet
"""


def test_load_paths_resolves_from_repo_root(tmp_path):
    config_path = tmp_path / "config.yml"
    config_path.write_text(CONFIG)

    paths = load_paths(config_path)

    assert paths == {"train": {"weather_train": ROOT_DIR / "data/weather.parquet"}}


GENERATION = pd.DataFrame({"solar": [50.0, 100.0], "capacity": [100.0, 200.0]})


def test_get_target_without_scaling():
    assert get_target(GENERATION, "solar", None).tolist() == [50.0, 100.0]


def test_get_target_divides_by_scale_column():
    assert get_target(GENERATION, "solar", "capacity").tolist() == [0.5, 0.5]


YEARS = pd.DataFrame(
    {"x": [1, 2, 3, 4]},
    index=pd.to_datetime(["2023-12-31", "2024-01-01", "2024-12-31", "2025-01-01"]),
)


def test_split_train_valid_keeps_2025_out():
    train, valid = split_train_valid(YEARS)

    assert train["x"].tolist() == [1]
    assert valid["x"].tolist() == [2, 3]
