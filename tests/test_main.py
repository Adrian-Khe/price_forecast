from pathlib import Path
from unittest.mock import patch

import pandas as pd

from price_forecast.main import main

HOURS = pd.date_range("2022-12-31 22:00", periods=4, freq="h")
TARGET = pd.DataFrame({"FR_load_actual": [1.0, 2.0, 3.0, 4.0]}, index=HOURS)
DATASET = TARGET.assign(hour=[22, 23, 0, 1])
PATHS = {"weather_train": "w", "network_train": "n", "target_train": "t"}


def test_main_selects_features_for_each_target():
    with (
        patch("price_forecast.main.pd.read_parquet", return_value=TARGET) as read,
        patch("price_forecast.main.load_paths", return_value=PATHS) as load_paths,
        patch("price_forecast.main.Preprocessing") as preprocessing,
        patch("price_forecast.main.FeatureSelector") as selector,
        patch("price_forecast.main.ModelTrainer") as trainer,
    ):
        preprocessing.return_value.build_dataset.return_value = DATASET
        selector.return_value.select.return_value = ["hour"]
        trainer.return_value.evaluate.return_value = {"MAE": 1.0}
        main(["--config", "custom.yml"])

    load_paths.assert_called_once_with(Path("custom.yml"))
    assert read.call_count == 3
    preprocessing.return_value.build_dataset.assert_called_once()
    selector.return_value.select.assert_called_once()
    trainer.return_value.tune.assert_called_once()
    trainer.return_value.evaluate.assert_called_once()
