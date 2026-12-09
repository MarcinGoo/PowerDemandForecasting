"""
Operational future forecasting module (48-hour Day-Ahead / Multi-Day horizon).
Trains the final XGBoost model on full historical data and generates recursive forecast trajectory.
"""

import os
import sys
sys.path.append(os.path.abspath('.'))
sys.path.append(os.path.abspath('..'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from xgboost import XGBRegressor
from src.time_series_utils import (
    create_time_features,
    forecast_recursive,
    get_forecast_feature_columns,
)

def generate_future_forecast(
    data_path: str = 'data/processed/pse_hourly_data.csv',
    output_csv_path: str = 'data/processed/future_forecast_48h.csv',
    output_fig_path: str = 'reports/figures/07_future_forecast_48h.png',
    horizon_hours: int = 48,
    test_rmse_mw: float = 434.39
) -> pd.DataFrame:
    """
    Generates an operational forecast for the next `horizon_hours` beyond the last historical timestamp.
    """
    df = pd.read_csv(data_path, index_col='dtime', parse_dates=True)
    
    # Feature engineering (leak-free: excludes target, contemporaneous grid/RES, and unforecasted RES lags)
    lags = [1, 2, 3, 24, 48, 168]
    rolling_windows = [6, 24, 168]
    df_feat = create_time_features(df, target_col='demand', lags=lags, rolling_windows=rolling_windows).dropna()
    feature_cols = get_forecast_feature_columns(df_feat, target_col='demand')
    
    X_all = df_feat[feature_cols]
    y_all = df_feat['demand']
    
    # Fit final model on all historical observations
    model = XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=5, subsample=0.85, colsample_bytree=0.85, random_state=42)
    model.fit(X_all, y_all)
    
    # Recursive multi-step forecasting
    forecast_series = forecast_recursive(
        model=model,
        history_df=df,
        horizon_hours=horizon_hours,
        feature_cols=feature_cols,
        target_col='demand',
        lags=lags,
        rolling_windows=rolling_windows,
    )
    
    # 95% Confidence bounds based on true 72h recursive out-of-sample RMSE
    margin = 1.96 * test_rmse_mw
    df_future = pd.DataFrame({
        'forecast_demand_mw': np.round(forecast_series.values, 1),
        'lower_bound_95': np.round(forecast_series.values - margin, 1),
        'upper_bound_95': np.round(forecast_series.values + margin, 1),
    }, index=pd.DatetimeIndex(forecast_series.index, name='timestamp'))
    
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    df_future.to_csv(output_csv_path)
    
    # Visualization of future trajectory
    plt.figure(figsize=(14, 6))
    last_hist_points = min(120, len(df))
    plt.plot(df.index[-last_hist_points:], df['demand'].iloc[-last_hist_points:], label='Historical Demand (Last 5 Days)', color='#1f77b4', lw=1.8)
    plt.plot(df_future.index, df_future['forecast_demand_mw'], label=f'XGBoost Model Forecast (Next {horizon_hours}h)', color='#d62728', lw=2.2, linestyle='--', marker='o', markersize=3)
    plt.fill_between(df_future.index, df_future['lower_bound_95'], df_future['upper_bound_95'], color='#d62728', alpha=0.18, label=f'95% Uncertainty Interval (±{margin:.0f} MW)')
    plt.axvline(df.index.max(), color='black', linestyle=':', lw=1.5, label='Forecast Origin (Present Time)')
    
    plt.title(f'Operational Power Demand Forecast for the Next {horizon_hours} Hours (XGBoost ML)', fontweight='bold', fontsize=12)
    plt.xlabel('Timestamp')
    plt.ylabel('Electricity Demand [MW]')
    plt.legend(loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.6)
    
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=10))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %H:%M'))
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(output_fig_path), exist_ok=True)
    plt.savefig(output_fig_path, dpi=150)
    plt.close()
    
    return df_future

if __name__ == '__main__':
    df_res = generate_future_forecast()
    print("48h operational future forecast successfully generated and saved.")
