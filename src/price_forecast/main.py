import argparse
from pathlib import Path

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
from price_forecast.utils import CONFIG_PATH, load_paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select features for each target.")
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="YAML file with the input data paths",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    paths = load_paths(args.config)
    weather_train = pd.read_parquet(paths["weather_train"])
    network_train = pd.read_parquet(paths["network_train"])
    target_data = pd.read_parquet(paths["target_train"])

    preprocessing = Preprocessing(weather_train, network_train, target_data)
    data = preprocessing.build_dataset()

    # 2025 belongs to the test year
    data = data.loc[:"2024"]
    train = data.loc[:"2022"]
    valid = data.loc["2023"]

    targets = list(target_data.columns)

    # Feature selection
    model_selector = DecisionTreeRegressor(criterion="absolute_error", random_state=0)
    selector = FeatureSelector(model_selector, metric="mae")

    selected = {}
    for target in targets:
        scale_by = SCALE_BY.get(target)
        features = CANDIDATES[target]
        selected[target] = selector.select(train, valid, features, target, scale_by)
        print(f"{target}: {selected[target]}")

    # Best model per target, chosen in notebooks/04_model_comparison.ipynb
    rows = {}
    for target in targets:
        model_name = BEST_MODELS[target]
        scale_by = SCALE_BY.get(target)
        y_train, y_valid = train[target], valid[target]
        if scale_by:
            y_train = y_train / train[scale_by]
            y_valid = y_valid / valid[scale_by]

        trainer = ModelTrainer(
            BASE_MODELS[model_name], param_grid=PARAM_GRIDS[model_name]
        )
        trainer.tune(train[selected[target]], y_train)
        metrics = trainer.evaluate(valid[selected[target]], y_valid)
        rows[target] = {"Model": model_name, **metrics}

    print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":  # pragma: no cover
    main()
