import argparse
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from price_forecast.candidates import (
    BASE_MODELS,
    BEST_MODELS,
    CANDIDATES,
    PARAM_GRIDS,
    SCALE_BY,
)
from price_forecast.feature_selection import FeatureSelector
from price_forecast.model_trainer import ModelTrainer
from price_forecast.preprocessing import Preprocessing
from price_forecast.utils import (
    CONFIG_PATH,
    RESULT_PATH,
    MODELS_PATH,
    load_paths,
    split_train_valid,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line (--config, --train, --summarize)."""
    parser = argparse.ArgumentParser(description="Select features for each target.")
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="YAML file with the input data paths",
    )
    parser.add_argument(
        "--train", action="store_true", help="Whether we train the model or not"
    )
    parser.add_argument(
        "--no-validation",
        action="store_true",
        help="Train on all available data without a validation split",
    )
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="Print the stored models with their hyperparameters and metrics",
    )
    return parser.parse_args(argv)


def train(paths: dict[str, Path], validation: bool = True) -> None:
    """Select features, tune the best model of each target and save them."""

    weather_train = pd.read_parquet(paths["weather_train"])
    network_train = pd.read_parquet(paths["network_train"])
    target_data = pd.read_parquet(paths["target_train"])

    preprocessing = Preprocessing(weather_train, network_train, target_data)
    data = preprocessing.build_dataset()

    if validation:
        train, valid = split_train_valid(data)
    else:
        train = data

    # always split on 2020-2023 / 2024 for feature selection
    # even if we train on all data
    selection_train, selection_valid = split_train_valid(data)

    targets = list(target_data.columns)

    # feature selection
    model_selector = DecisionTreeRegressor(criterion="absolute_error", random_state=0)
    selector = FeatureSelector(model_selector, metric="mae")

    selected = {}
    for target in targets:
        scale_by = SCALE_BY.get(target)
        features = CANDIDATES[target]
        selected[target] = selector.select(
            selection_train,
            selection_valid,
            features,
            target,
            scale_by,
        )
        print(f"{target}: {selected[target]}")

    # best model per target
    trained_models = {}
    for target in targets:
        model_name = BEST_MODELS[target]
        scale_by = SCALE_BY.get(target)
        y_train = train[target]
        if scale_by:
            y_train = y_train / train[scale_by]

        trainer = ModelTrainer(
            BASE_MODELS[model_name], param_grid=PARAM_GRIDS[model_name]
        )
        trainer.tune(train[selected[target]], y_train)
        if validation:
            y_valid = valid[target]
            if scale_by:
                y_valid = y_valid / valid[scale_by]
            trainer.evaluate(valid[selected[target]], y_valid)
        trained_models[target] = trainer

    model_to_save = {}
    for target in targets:
        model_to_save[target] = {
            "features": selected[target],
            "trained_model": trained_models[target],
        }

    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    # we save the model with its features, and its evaluations metrics
    joblib.dump(model_to_save, f"{MODELS_PATH}/{version}.joblib")


def predict(paths: dict[str, dict[str, Path]]):
    """Predict the test year with the latest saved models."""
    weather_test = pd.read_parquet(paths["weather_test"])
    network_test = pd.read_parquet(paths["network_test"])
    # target_test = pd.read_parquet(paths["target_test"])

    preprocessing = Preprocessing(weather_test, network_test, None)
    data = preprocessing.build_dataset()
    latest_model_path = sorted(MODELS_PATH.iterdir())[-1]
    models = joblib.load(latest_model_path)
    predictions = {}
    for target in models:

        selected_features = models[target]["features"]
        trained_model = models[target]["trained_model"]
        predictions[target] = trained_model.predict(data[selected_features])

        scale_by = SCALE_BY.get(target)

        if scale_by:
            predictions[target] *= data[scale_by]

    predictions = pd.DataFrame(predictions, index=data.index).assign(start_date=data.index)
    print(predictions)
    predictions.to_parquet(RESULT_PATH / "test_predictions.parquet")


def summarize() -> None:
    """Print every stored model with its hyperparameters and validation metrics."""
    models = []
    for model_path in sorted(MODELS_PATH.glob("*.joblib")):
        for target, saved in joblib.load(model_path).items():
            trainer = saved["trained_model"]
            models.append(
                {
                    "version": model_path.stem,
                    "target": target,
                    "model": type(trainer.best_model).__name__,
                    "params": trainer.best_params,
                    "MAE": trainer.mae,
                    "RMSE": trainer.rmse,
                    "MAPE %": trainer.mape,
                }
            )
    print(pd.DataFrame(models).to_string(index=False))


def main(argv: list[str] | None = None) -> None:
    """Run summarize, train or predict depending on the arguments."""
    args = parse_args(argv)
    paths = load_paths(args.config)
    if args.summarize:
        summarize()
    elif args.train:
        train(paths["train"], validation=not args.no_validation)
    else:
        predict(paths["test"])


if __name__ == "__main__":
    main()
