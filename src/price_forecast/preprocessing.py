from typing import Literal

import pandas as pd

MissingMethod = Literal["drop", "interpolate", "mean"]


class Preprocessing:
    def __init__(
        self,
        weather_data: pd.DataFrame,
        network: pd.DataFrame,
        target_data: pd.DataFrame | None = None,
    ) -> None:
        self.weather_data = weather_data
        self.network = network
        self.target_data = target_data

    def add_calendar(self, df: pd.DataFrame) -> pd.DataFrame:
        time = pd.DatetimeIndex(df.index)
        return df.assign(
            hour=time.hour,
            dayofweek=time.dayofweek,
            dayofyear=time.dayofyear,
        )

    def france_mean(self, weather: pd.DataFrame) -> pd.DataFrame:
        """Average each weather variable over all tiles: one column per variable."""
        return weather.T.groupby("weather_var").mean().T

    def handle_missing(
        self,
        df: pd.DataFrame,
        method: MissingMethod = "interpolate",
        max_hours: int = 3,
    ) -> pd.DataFrame:
        """Drop rows, interpolate short gaps or fill with the column mean."""
        if method == "drop":
            return df.dropna()
        if method == "interpolate":
            return df.interpolate(method="time", limit=max_hours, limit_area="inside")
        if method == "mean":
            return df.fillna(df.mean())
        raise ValueError(f"Unknown method: {method}")

    def build_dataset(self) -> pd.DataFrame:
        features = self.france_mean(self.weather_data).join(self.network)
        features = self.handle_missing(features)
        features = self.add_calendar(features)
        if self.target_data is not None:
            features = features.join(self.target_data)
            features = features.dropna(subset=self.target_data.columns)
        return features
