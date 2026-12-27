import pandas as pd

from price_forecast.utils import ROOT_DIR, get_target, load_paths

CONFIG = """paths:
  weather_train: data/weather.parquet
"""


def test_load_paths_resolves_from_repo_root(tmp_path):
    config_path = tmp_path / "config.yml"
    config_path.write_text(CONFIG)

    paths = load_paths(config_path)

    assert paths == {"weather_train": ROOT_DIR / "data/weather.parquet"}


GENERATION = pd.DataFrame({"solar": [50.0, 100.0], "capacity": [100.0, 200.0]})


def test_get_target_without_scaling():
    assert get_target(GENERATION, "solar", None).tolist() == [50.0, 100.0]


def test_get_target_divides_by_scale_column():
    assert get_target(GENERATION, "solar", "capacity").tolist() == [0.5, 0.5]
