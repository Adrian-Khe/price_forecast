from pathlib import Path

import pandas as pd

from price_forecast.preprocessing import Preprocessing

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def main() -> None:
    weather_train = pd.read_parquet(DATA_DIR / "weather_train.parquet")
    network_train = pd.read_parquet(DATA_DIR / "network_train.parquet")
    target_data = pd.read_parquet(DATA_DIR / "target_train.parquet")

    preprocessing = Preprocessing(weather_train, network_train, target_data)
    joined_data = preprocessing.build_dataset()
    print(joined_data)


if __name__ == "__main__":  # pragma: no cover
    main()
