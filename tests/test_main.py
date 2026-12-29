import pandas as pd

HOURS = pd.date_range("2023-12-31 22:00", periods=4, freq="h")
DATASET = pd.DataFrame({"FR_load_actual": [1.0, 2.0, 3.0, 4.0]}, index=HOURS)
PATHS = {"train": {"weather_train": "w", "network_train": "n", "target_train": "t"}}
