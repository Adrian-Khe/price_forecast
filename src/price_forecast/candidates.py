from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

# weather_train.parquet mean
WEATHER = [
    "100ws",  # wind speed at 100 m
    "2t",  # temperature at 2 m
    "ssrd",  # solar radiation
    "tcc",  # cloud cover
]
# index
CALENDAR = [
    "hour",  # hour of day
    "dayofweek",  # day of week
    "dayofyear",  # day of year
]
# network_train.parquet
FUEL_PRICES = [
    "EEX_CARBON",  # CO2 price
    "EEX_COAL",  # coal price
    "EEX_GAS_PEG",  # gas price
]
# network_train.parquet
CAPACITY = [
    "FR_capacity_solar",  # installed solar capacity
    "FR_capacity_wind",  # installed wind capacity
]
# network_train.parquet
AVAILABILITY = [
    "FR_availability_coal",  # available coal capacity
    "FR_availability_gas",  # available gas capacity
    "FR_availability_hydro",  # available hydro capacity
    "FR_availability_nuclear",  # available nuclear capacity
]

CANDIDATES = {
    "FR_load_actual": WEATHER + CALENDAR,
    "FR_solar_actual": WEATHER + CALENDAR + ["FR_capacity_solar"],
    "FR_wind_actual": WEATHER + CALENDAR + ["FR_capacity_wind"],
    "FR_price_actual": WEATHER + CALENDAR + FUEL_PRICES + CAPACITY + AVAILABILITY,
}

SCALE_BY = {
    "FR_solar_actual": "FR_capacity_solar",
    "FR_wind_actual": "FR_capacity_wind",
}

PARAM_GRIDS = {
    "LinearRegression": {},
    "RandomForest": {
        "n_estimators": [50, 100, 200],
        "max_depth": [10, 15, 20],
        "min_samples_leaf": [2, 5, 10],
        "max_features": ["sqrt", "log2"],
    },
    "HistGradientBoosting": {
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_iter": [100, 200],
        "min_samples_leaf": [5, 10, 20],
    },
}

BASE_MODELS = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(n_jobs=-1, random_state=0),
    "HistGradientBoosting": HistGradientBoostingRegressor(random_state=0),
}

# Winner per target (validation MAE) in notebooks/04_model_comparison.ipynb
BEST_MODELS = {
    "FR_load_actual": "HistGradientBoosting",
    "FR_price_actual": "LinearRegression",
    "FR_solar_actual": "HistGradientBoosting",
    "FR_wind_actual": "HistGradientBoosting",
}
