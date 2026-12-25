from unittest.mock import patch

from price_forecast.main import main


def test_main_builds_dataset():
    with (
        patch("price_forecast.main.pd.read_parquet") as read,
        patch("price_forecast.main.Preprocessing") as preprocessing,
    ):
        main()

    assert read.call_count == 3
    preprocessing.return_value.build_dataset.assert_called_once()
