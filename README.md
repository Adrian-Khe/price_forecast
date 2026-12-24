# price_forecast

Hourly forecasting of French power load, solar, wind and spot price (2025 test year).

## Setup

```bash
poetry install
mkdir -p data
poetry run gdown 10XY9d8qdAPuN7YMGEkuC6tCoun7XR5cn -O data/archive.zip
unzip -o data/archive.zip -d data && rm -rf data/archive.zip data/__MACOSX
```

## Usage

```bash
poetry run price-forecast
```

## Tests

```bash
poetry run pytest
```

## Layout

- `src/price_forecast/`: package code
- `tests/`: unit tests
- `data/`, `models/`: local data and model artifacts (not versioned)