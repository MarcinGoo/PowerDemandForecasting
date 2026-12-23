"""
Robustness checks behind the reported results.

1. XGBoost: rolling-origin CV and 72h holdout repeated over 10 random seeds, because the
   model subsamples rows and columns and a single seed is not representative.
2. Prediction intervals: coverage of the hour-of-day 95% bands on windows that were
   not used to estimate them (leave-one-window-out).
3. SARIMA: the same 12 windows as XGBoost, for demand history only and for lagged
   PV/wind inputs (the only PV/wind values known at the forecast origin).

Run from repository root:
    python -m src.robustness_checks
"""

import warnings
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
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
SARIMA_TRAIN_HOURS = 60 * 24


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


def evaluate_sarima(df: pd.DataFrame, res_lag: Optional[int] = None) -> pd.DataFrame:
    """SARIMA(2,1,1)x(1,1,1,24) on the 12 CV windows; `res_lag` adds PV/wind lagged by that many hours."""
    df = df.asfreq("h")
    exog = None if res_lag is None else df[["pv", "wi"]].shift(res_lag)
    cutoffs = np.linspace(MIN_TRAIN_HOURS, len(df) - 2 * HORIZON, num=12, dtype=int)
    rows = []
    for window, cut in enumerate(cutoffs, start=1):
        train, test = slice(cut - SARIMA_TRAIN_HOURS, cut), slice(cut, cut + HORIZON)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = SARIMAX(
                df["demand"].iloc[train],
                exog=None if exog is None else exog.iloc[train],
                order=(2, 1, 1),
                seasonal_order=(1, 1, 1, 24),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=60)
        pred = fitted.forecast(HORIZON, exog=None if exog is None else exog.iloc[test])
        m = calculate_metrics(df["demand"].iloc[test], pred)
        rows.append({
            "variant": "demand only" if res_lag is None else f"PV/wind lagged {res_lag}h",
            "window": window,
            "val_start": df.index[cut],
            "MAE": m["MAE"],
            "RMSE": m["RMSE"],
            "MAPE": m["MAPE [%]"],
            "converged": bool(fitted.mle_retvals["converged"]),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    data = pd.read_csv(DATA_PATH, index_col="dtime", parse_dates=True)

    seeds = evaluate_seeds(data)
    seeds.to_csv("data/processed/xgb_seed_robustness.csv", index=False)
    print(seeds.iloc[:, :8].describe().loc[["mean", "std", "min", "max"]].round(3).to_string())

    sarima = pd.concat([evaluate_sarima(data, lag) for lag in (None, 72, 168)], ignore_index=True)
    sarima.to_csv("data/processed/sarima_rolling_cv.csv", index=False)
    print(sarima.groupby("variant")[["MAE", "RMSE", "MAPE", "converged"]].mean().round(2).to_string())
