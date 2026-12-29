import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit


class ModelTrainer:
    """Train and tune models with GridSearchCV."""

    def __init__(
        self,
        model: BaseEstimator,
        param_grid: dict | None = None,
        cv: int = 3,
        scoring: str = "neg_mean_absolute_error",
        n_jobs: int = -1,
    ) -> None:
        """param_grid: GridSearchCV grid (no tuning if empty); cv: time splits."""
        self.model = model
        self.param_grid = param_grid or {}
        self.cv = cv
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.best_model = None
        self.best_params = None
        self.mae = None
        self.rmse = None
        self.mape = None

    def tune(self, X_train: pd.DataFrame, y_train: pd.Series) -> BaseEstimator:
        """Fit the model, tuned with GridSearchCV when a grid is given."""
        if not self.param_grid:
            self.best_model = clone(self.model)
            self.best_model.fit(X_train, y_train)
            self.best_params = {}
            return self.best_model

        gs = GridSearchCV(
            self.model,
            self.param_grid,
            cv=TimeSeriesSplit(n_splits=self.cv),
            scoring=self.scoring,
            n_jobs=self.n_jobs,
            verbose=0,
        )
        gs.fit(X_train, y_train)
        self.best_model = gs.best_estimator_
        self.best_params = gs.best_params_
        return self.best_model

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict with the fitted model."""
        if self.best_model is None:
            raise ValueError("Model not tuned yet. Call tune() first.")

        return self.best_model.predict(X)

    def evaluate(
        self,
        X_valid: pd.DataFrame,
        y_valid: pd.Series,
    ) -> dict:
        """Return MAE, RMSE and MAPE on the validation set (also stored on self)."""
        predictions = self.predict(X_valid)
        self.mae = mean_absolute_error(y_valid, predictions)
        self.rmse = np.sqrt(mean_squared_error(y_valid, predictions))
        self.mape = 100 * self.mae / y_valid.abs().mean()

        return {"MAE": self.mae, "RMSE": self.rmse, "MAPE %": self.mape}
