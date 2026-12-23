"""
Robustness checks behind the reported results.

1. XGBoost: rolling-origin CV and 72h holdout repeated over 10 random seeds, because the
   model subsamples rows and columns and a single seed is not representative.
2. Prediction intervals: coverage of the hour-of-day 95% bands on windows that were
   not used to estimate them (leave-one-window-out).

Run from repository root:
    python -m src.robustness_checks
"""

from typing import Any, Callable

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.time_series_utils import (
    calculate_metrics,
    compute_hourly_quantile_intervals,
    create_time_features,
    forecast_recursive,
    get_forecast_feature_columns,
    rolling_origin_cv,
)

DATA_PATH = "data/processed/pse_hourly_data.csv"
SEEDS = range(10)
HORIZON = 72
MIN_TRAIN_HOURS = 2160


def make_xgb(seed: int) -> XGBRegressor:
    """XGBoost with the hyperparameters used in notebook 03."""
    return XGBRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=seed,
    )


def interval_coverage(residuals: pd.DataFrame) -> tuple[float, float]:
    """Returns (in-sample, leave-one-window-out) coverage of the hourly 95% bands."""

    def covered(bands: pd.DataFrame, rows: pd.DataFrame) -> pd.Series:
        b = bands.loc[rows["hour"]]
        return (rows["error"] >= b["q_lower"].to_numpy()) & (rows["error"] <= b["q_upper"].to_numpy())

    in_sample = covered(compute_hourly_quantile_intervals(residuals), residuals).mean()
    held_out = [
        covered(compute_hourly_quantile_intervals(residuals[residuals["window"] != w]), rows)
        for w, rows in residuals.groupby("window")
    ]
    return float(in_sample), float(pd.concat(held_out).mean())


def evaluate_seeds(df: pd.DataFrame, model_factory: Callable[[int], Any] = make_xgb) -> pd.DataFrame:
    """Per-seed, per-window MAE plus holdout MAE and interval coverage."""
    features = create_time_features(df).dropna()
    cols = get_forecast_feature_columns(features)
    rows = []
    for seed in SEEDS:
        metrics, residuals = rolling_origin_cv(
            df, features, cols, lambda: model_factory(seed),
            horizon_hours=HORIZON, min_train_hours=MIN_TRAIN_HOURS, test_holdout_hours=HORIZON,
        )
        model = model_factory(seed).fit(features[cols].iloc[:-HORIZON], features["demand"].iloc[:-HORIZON])
        holdout = forecast_recursive(model, df.iloc[:-HORIZON], HORIZON, cols)
        in_sample, held_out = interval_coverage(residuals)
        rows.append({
            "seed": seed,
            "cv_mae": metrics["xgb_MAE"].mean(),
            "cv_rmse": metrics["xgb_RMSE"].mean(),
            "cv_mape": metrics["xgb_MAPE"].mean(),
            "windows_beating_naive": int((metrics["xgb_MAE"] < metrics["snaive_MAE"]).sum()),
            "holdout_mae": calculate_metrics(df["demand"].iloc[-HORIZON:], holdout)["MAE"],
            "coverage_in_sample": in_sample,
            "coverage_held_out": held_out,
            **{f"mae_w{w}": m for w, m in zip(metrics["window"], metrics["xgb_MAE"])},
        })
    return pd.DataFrame(rows).round(4)


if __name__ == "__main__":
    data = pd.read_csv(DATA_PATH, index_col="dtime", parse_dates=True)

    seeds = evaluate_seeds(data)
    seeds.to_csv("data/processed/xgb_seed_robustness.csv", index=False)
    print(seeds.iloc[:, :8].describe().loc[["mean", "std", "min", "max"]].round(3).to_string())
