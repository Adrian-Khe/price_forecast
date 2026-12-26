from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import mean_absolute_error, mean_squared_error

Metric = Literal["mae", "mse", "rmse"]

VALID_METRICS = ("mae", "mse", "rmse")


class FeatureSelector:
    """Drop the features whose removal does not make the validation error worse."""

    def __init__(
        self, model: BaseEstimator, metric: Metric = "mae", min_gain: float = 0.0
    ) -> None:
        if metric not in VALID_METRICS:
            raise ValueError(f"Unknown metric: {metric}")
        self.model = model
        self.metric = metric
        self.min_gain = min_gain

    def importance(
        self,
        train: pd.DataFrame,
        valid: pd.DataFrame,
        features: list[str],
        target: str,
        scale_by: str | None = None,
    ) -> pd.Series:
        """Error increase when a feature is removed, sorted decreasingly.

        With scale_by, the target is divided by that column (e.g. installed capacity).
        """
        y_train = self._target(train, target, scale_by)
        y_valid = self._target(valid, target, scale_by)

        baseline = self._error(train, valid, y_train, y_valid, features)
        impact = {}
        for feature in features:
            # we remove the feature
            remaining = [f for f in features if f != feature]
            error = self._error(train, valid, y_train, y_valid, remaining)
            impact[feature] = error - baseline

        importance = pd.Series(impact)
        return importance.sort_values(ascending=False)

    def select(
        self,
        train: pd.DataFrame,
        valid: pd.DataFrame,
        features: list[str],
        target: str,
        scale_by: str | None = None,
    ) -> list[str]:
        """Remove the least useful feature one at a time.

        Stops when every remaining feature lowers the error by more than min_gain.
        """
        kept = list(features)
        while len(kept) > 1:
            importance = self.importance(train, valid, kept, target, scale_by)
            worst = importance.index[-1]
            if importance[worst] > self.min_gain:
                break
            kept.remove(worst)
        return kept

    def _error(
        self,
        train: pd.DataFrame,
        valid: pd.DataFrame,
        y_train: pd.Series,
        y_valid: pd.Series,
        features: list[str],
    ) -> float:
        model = clone(self.model)
        model.fit(train[features], y_train)
        predictions = model.predict(valid[features])

        if self.metric == "mae":
            return mean_absolute_error(y_valid, predictions)
        mse = mean_squared_error(y_valid, predictions)
        if self.metric == "mse":
            return mse
        return float(np.sqrt(mse))

    @staticmethod
    def _target(df: pd.DataFrame, target: str, scale_by: str | None) -> pd.Series:
        return df[target] if scale_by is None else df[target] / df[scale_by]
