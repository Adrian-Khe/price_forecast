import numpy as np
import pandas as pd
import pytest

from price_forecast.preprocessing import Preprocessing

HOURS = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC", name="start_date")


WEATHER = pd.DataFrame(
    [[10.0, 100.0, 20.0, 300.0]] * len(HOURS),
    index=HOURS,
    columns=pd.MultiIndex.from_product(
        [["FR"], ["tile_a", "tile_b"], ["2t", "ssrd"]],
        names=["zone", "tile_id", "weather_var"],
    ),
)


def test_france_mean_averages_each_variable_over_tiles():
    result = Preprocessing(WEATHER, NETWORK).france_mean(WEATHER)

    assert list(result.columns) == ["2t", "ssrd"]
    assert (result["2t"] == 15.0).all()
    assert (result["ssrd"] == 200.0).all()


NETWORK = pd.DataFrame({"EEX_GAS_PEG": [30.0, np.nan, np.nan, 60.0]}, index=HOURS)
TARGET = pd.DataFrame(
    {"FR_load_actual": [50_000.0, np.nan, 52_000.0, 53_000.0]}, index=HOURS
)
FEATURE_COLUMNS = [
    "2t",
    "ssrd",
    "EEX_GAS_PEG",
    "hour",
    "dayofweek",
    "dayofyear",
    "month",
]


def test_build_dataset_fills_feature_gaps_and_drops_target_gaps():
    data = Preprocessing(WEATHER, NETWORK, TARGET).build_dataset()

    assert list(data.columns) == [*FEATURE_COLUMNS, "FR_load_actual"]
    assert data["EEX_GAS_PEG"].tolist() == [30.0, 50.0, 60.0]
    assert data["FR_load_actual"].notna().all()
    assert len(data) == 3


def test_build_dataset_without_target():
    data = Preprocessing(WEATHER, NETWORK).build_dataset()

    assert list(data.columns) == FEATURE_COLUMNS


CALENDAR = pd.DataFrame(
    index=pd.DatetimeIndex(
        ["2024-01-01 00:00", "2024-07-01 21:00", "2024-07-01 22:00"], tz="UTC"
    )
)


def test_add_calendar_uses_index_time():
    result = Preprocessing(WEATHER, NETWORK).add_calendar(CALENDAR)

    assert result["hour"].tolist() == [0, 21, 22]
    assert result["dayofweek"].tolist() == [0, 0, 0]
    assert result["dayofyear"].tolist() == [1, 183, 183]
    assert result["month"].tolist() == [1, 7, 7]


MISSING = pd.DataFrame(
    {"x": [np.nan, 1.0, np.nan, np.nan, np.nan, 5.0, np.nan]},
    index=pd.date_range("2024-01-01", periods=7, freq="h", tz="UTC"),
)


def test_handle_missing_interpolates_inside_gaps_only():
    result = Preprocessing(WEATHER, NETWORK).handle_missing(MISSING, "interpolate")

    values = result["x"].replace(np.nan, None).tolist()
    assert values == [None, 1.0, 2.0, 3.0, 4.0, 5.0, None]


def test_handle_missing_fills_with_column_mean():
    result = Preprocessing(WEATHER, NETWORK).handle_missing(MISSING, "mean")

    assert result["x"].tolist() == [3.0, 1.0, 3.0, 3.0, 3.0, 5.0, 3.0]


def test_handle_missing_drops_rows_with_nan():
    result = Preprocessing(WEATHER, NETWORK).handle_missing(MISSING, "drop")

    assert result["x"].tolist() == [1.0, 5.0]


def test_handle_missing_rejects_unknown_method():
    with pytest.raises(ValueError, match="Unknown method: median"):
        Preprocessing(WEATHER, NETWORK).handle_missing(MISSING, method="median")
