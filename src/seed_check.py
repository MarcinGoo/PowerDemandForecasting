"""
Rolling-origin results of the final XGBoost model for 10 random seeds.

Run from repository root:
    python -m src.seed_check
"""

import pandas as pd
from xgboost import XGBRegressor

from src.model_params import XGB_PARAMS
from src.time_series_utils import create_time_features, get_forecast_feature_columns, rolling_origin_cv

DATA_PATH = "data/processed/pse_hourly_data.csv"
OUTPUT_PATH = "data/processed/xgb_seed_check.csv"

if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH, index_col="dtime", parse_dates=True)
    features = create_time_features(df).dropna()
    cols = get_forecast_feature_columns(features)
    rows = []
    for seed in range(10):
        metrics, _ = rolling_origin_cv(
            df, features, cols, lambda: XGBRegressor(**{**XGB_PARAMS, "random_state": seed}), min_train_hours=2160
        )
        rows.append({
            "seed": seed,
            "cv_mae": metrics["xgb_MAE"].mean(),
            "windows_beating_naive": int((metrics["xgb_MAE"] < metrics["snaive_MAE"]).sum()),
        })
    result = pd.DataFrame(rows).round(2)
    result.to_csv(OUTPUT_PATH, index=False)
    print(result.to_string(index=False))
    print(result["cv_mae"].describe().round(1).to_string())
