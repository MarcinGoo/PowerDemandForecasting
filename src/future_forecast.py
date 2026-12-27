"""
Operational future forecasting module (48-hour Day-Ahead / Multi-Day horizon).
Trains the final XGBoost model on full historical data, generates a recursive forecast
trajectory, and applies hour-of-day empirical 95% quantile uncertainty bounds.

Run from repository root:
    python -m src.future_forecast
"""

import os
from typing import Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from xgboost import XGBRegressor
from src.hyperparameter_tuning import MIN_TRAIN_HOURS, select_params
from src.model_params import XGB_PARAMS
from src.time_series_utils import (
    create_time_features,
    forecast_recursive,
    get_forecast_feature_columns,
    rolling_origin_cv,
    compute_hourly_quantile_intervals,
)


def _load_or_compute_hourly_quantiles(
    df: pd.DataFrame,
    df_feat: pd.DataFrame,
    feature_cols: list,
    quantiles_path: Optional[str],
    grid_scores_path: str,
    lags: list,
    rolling_windows: list,
) -> pd.DataFrame:
    """
    Loads precomputed per-hour residual quantiles if available, or estimates them
    via rolling-origin out-of-sample cross-validation. The settings are selected before
    each window, using only tuning windows that ended before it starts.
    """
    if quantiles_path and os.path.exists(quantiles_path):
        q_df = pd.read_csv(quantiles_path, index_col="hour")
        if {"q_lower", "q_upper"}.issubset(q_df.columns) and len(q_df) == 24:
            return q_df

    grid_scores = pd.read_csv(grid_scores_path)

    def tuned_model(window_start):
        params, _ = select_params(grid_scores, window_start)
        return XGBRegressor(**params)

    _, residuals_df = rolling_origin_cv(
        df=df,
        df_features=df_feat,
        feature_cols=feature_cols,
        model_factory=None,
        window_model_factory=tuned_model,
        horizon_hours=72,
        n_windows=12,
        min_train_hours=MIN_TRAIN_HOURS,
        test_holdout_hours=72,
        target_col="demand",
        lags=lags,
        rolling_windows=rolling_windows,
    )
    q_df = compute_hourly_quantile_intervals(residuals_df)
    if quantiles_path:
        os.makedirs(os.path.dirname(quantiles_path), exist_ok=True)
        q_df.to_csv(quantiles_path)
    return q_df


def generate_future_forecast(
    data_path: str = "data/processed/pse_hourly_data.csv",
    output_csv_path: str = "data/processed/future_forecast_48h.csv",
    output_fig_path: str = "reports/figures/07_future_forecast_48h.png",
    quantiles_path: Optional[str] = "data/processed/hourly_error_quantiles.csv",
    horizon_hours: int = 48,
) -> pd.DataFrame:
    """
    Generates an operational demonstration forecast for the next `horizon_hours`
    beyond the last historical timestamp, using empirical hour-of-day 95% error quantiles.
    """
    df = pd.read_csv(data_path, index_col="dtime", parse_dates=True)

    # Feature engineering (leak-free: excludes target, contemporaneous grid/RES, and unforecasted RES lags)
    lags = [1, 2, 3, 24, 48, 168]
    rolling_windows = [6, 24, 168]
    df_feat = create_time_features(df, target_col="demand", lags=lags, rolling_windows=rolling_windows).dropna()
    feature_cols = get_forecast_feature_columns(df_feat, target_col="demand")

    hourly_quantiles = _load_or_compute_hourly_quantiles(
        df=df,
        df_feat=df_feat,
        feature_cols=feature_cols,
        quantiles_path=quantiles_path,
        grid_scores_path=os.path.join(os.path.dirname(data_path), "xgb_grid_search.csv"),
        lags=lags,
        rolling_windows=rolling_windows,
    )

    X_all = df_feat[feature_cols]
    y_all = df_feat["demand"]

    # Fit final model on all historical observations
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(X_all, y_all)

    # Recursive multi-step forecasting
    forecast_series = forecast_recursive(
        model=model,
        history_df=df,
        horizon_hours=horizon_hours,
        feature_cols=feature_cols,
        target_col="demand",
        lags=lags,
        rolling_windows=rolling_windows,
    )

    # Hour-of-day empirical 95% uncertainty bounds (2.5th to 97.5th percentile of out-of-sample residuals)
    hours = forecast_series.index.hour
    q_lower = hourly_quantiles.loc[hours, "q_lower"].to_numpy()
    q_upper = hourly_quantiles.loc[hours, "q_upper"].to_numpy()

    lower_bounds = forecast_series.values + q_lower
    upper_bounds = forecast_series.values + q_upper

    df_future = pd.DataFrame(
        {
            "forecast_demand_mw": np.round(forecast_series.values, 1),
            "lower_bound_95": np.round(lower_bounds, 1),
            "upper_bound_95": np.round(upper_bounds, 1),
            "band_width_mw": np.round(upper_bounds - lower_bounds, 1),
        },
        index=pd.DatetimeIndex(forecast_series.index, name="timestamp"),
    )

    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    df_future.to_csv(output_csv_path)

    # Visualization of future trajectory
    origin_ts = df.index.max()
    mean_half_width = float(np.mean((upper_bounds - lower_bounds) / 2.0))
    plt.figure(figsize=(14, 6))
    last_hist_points = min(120, len(df))
    plt.plot(
        df.index[-last_hist_points:],
        df["demand"].iloc[-last_hist_points:],
        label="Historical Demand (Last 5 Days)",
        color="#1f77b4",
        lw=1.8,
    )
    plt.plot(
        df_future.index,
        df_future["forecast_demand_mw"],
        label=f"XGBoost Model Forecast (Next {horizon_hours}h)",
        color="#d62728",
        lw=2.2,
        linestyle="--",
        marker="o",
        markersize=3,
    )
    plt.fill_between(
        df_future.index,
        df_future["lower_bound_95"],
        df_future["upper_bound_95"],
        color="#d62728",
        alpha=0.18,
        label=f"Hourly Empirical 95% Interval (avg half-width +/-{mean_half_width:.0f} MW)",
    )
    plt.axvline(
        origin_ts,
        color="black",
        linestyle=":",
        lw=1.5,
        label=f"Forecast Origin ({origin_ts:%Y-%m-%d %H:%M})",
    )

    plt.title(
        f"Operational Demonstration Forecast ({horizon_hours}h Ahead from {origin_ts:%Y-%m-%d %H:%M}) - XGBoost ML",
        fontweight="bold",
        fontsize=12,
    )
    plt.xlabel("Timestamp")
    plt.ylabel("Electricity Demand [MW]")
    plt.legend(loc="upper left")
    plt.grid(True, linestyle="--", alpha=0.6)

    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=10))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.tight_layout()

    os.makedirs(os.path.dirname(output_fig_path), exist_ok=True)
    plt.savefig(output_fig_path, dpi=150)
    plt.close()

    return df_future


if __name__ == "__main__":
    df_res = generate_future_forecast()
    print("48h operational demonstration forecast successfully generated and saved.")
