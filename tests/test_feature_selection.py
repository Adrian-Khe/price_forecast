import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from price_forecast.feature_selection import FeatureSelector

RNG = np.random.default_rng(0)
INDEX = pd.date_range("2024-01-01", periods=200, freq="h")
SIGNAL = pd.DataFrame(
    {"useful": RNG.normal(size=200), "noise": 1.0}, index=INDEX
).assign(capacity=2.0)
SIGNAL["target"] = 3 * SIGNAL["useful"] * SIGNAL["capacity"]


def test_select_keeps_only_useful_features():
    selector = FeatureSelector(LinearRegression())

    selected = selector.select(
        SIGNAL.iloc[:100], SIGNAL.iloc[100:], ["useful", "noise"], "target"
    )

    assert selected == ["useful"]


def test_importance_scales_target_by_column():
    selector = FeatureSelector(LinearRegression())

    importance = selector.importance(
        SIGNAL.iloc[:100],
        SIGNAL.iloc[100:],
        ["useful", "noise"],
        "target",
        scale_by="capacity",
    )

    assert importance.index[0] == "useful"


def test_unknown_metric_raises():
    with pytest.raises(ValueError):
        FeatureSelector(LinearRegression(), metric="r2")


def test_select_removes_redundant_feature_one_at_a_time():
    data = SIGNAL.assign(copy=SIGNAL["useful"])
    selector = FeatureSelector(LinearRegression(), min_gain=1e-9)

    selected = selector.select(
        data.iloc[:100], data.iloc[100:], ["useful", "copy", "noise"], "target"
    )

    assert len(selected) == 1
    assert selected[0] in ("useful", "copy")
