# price_forecast

Hourly forecast of French power load, solar, wind and spot price for 2025.

## Setup

```bash
poetry install
mkdir -p data
poetry run gdown 10XY9d8qdAPuN7YMGEkuC6tCoun7XR5cn -O data/archive.zip
unzip -o data/archive.zip -d data && rm -rf data/archive.zip data/__MACOSX
```

Data paths are listed in `config/config_template.yml`; use `--config` for another file.

## Usage

```bash
poetry run price-forecast --train      # select features, tune and save the models
poetry run price-forecast --summarize  # list saved models: params, MAE, RMSE, MAPE
poetry run price-forecast --train --no-validation # trains on all data with no validation
poetry run price-forecast              # predict 2025 with the latest saved model
```

Models are saved in `models/` as `YYYYMMDD_HHMMSS.joblib` (one file per training run).
Run `--train` before predicting.

## Method

- Train 2020-2023, validation 2024.
- Features are selected per target by backward elimination on the validation MAE.
- Solar and wind are predicted as a share of installed capacity, then multiplied back.
- The model of each target is chosen in `notebook/model_comparison.ipynb`
  and set in `BEST_MODELS` (`candidates.py`).
- Hyperparameters are tuned with `GridSearchCV` and `TimeSeriesSplit`.

## Model comparison

![Model comparison by target](docs/model_comparison.png)

Full details and parameters: [notebook/model_comparison.ipynb](notebook/model_comparison.ipynb).

## Development

```bash
poetry run pytest
poetry run flake8 src tests
```

## Layout

- `src/price_forecast/`: package code
- `tests/`: unit tests
