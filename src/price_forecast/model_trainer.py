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
        """
        Initialize ModelTrainer.

        Args:
            model: Base sklearn model to tune
            param_grid: Dictionary of parameters for GridSearchCV.
                If empty/None, no tuning.
            cv: Number of time series splits (training data must be time-ordered)
            scoring: Scoring metric for GridSearchCV
            n_jobs: Number of parallel jobs (-1 for all cores)
        """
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
        """
        Tune model using GridSearchCV if param_grid is provided.

        Args:
            X_train: Training features
            y_train: Training target

        Returns:
            Tuned model (or original model if no param_grid)
        """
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
        """
        Make predictions using the tuned model.

        Args:
            X: Features to predict on

        Returns:
            Array of predictions
        """
        if self.best_model is None:
            raise ValueError("Model not tuned yet. Call tune() first.")

        return self.best_model.predict(X)

    def evaluate(
        self,
        X_valid: pd.DataFrame,
        y_valid: pd.Series,
    ) -> dict:
        """
        Evaluate tuned model on validation set.

        Args:
            X_valid: Validation features
            y_valid: Validation target

        Returns:
            Dictionary with MAE, RMSE, MAPE %
        """
        predictions = self.predict(X_valid)
        self.mae = mean_absolute_error(y_valid, predictions)
        self.rmse = np.sqrt(mean_squared_error(y_valid, predictions))
        self.mape = 100 * self.mae / y_valid.abs().mean()

        return {"MAE": self.mae, "RMSE": self.rmse, "MAPE %": self.mape}
