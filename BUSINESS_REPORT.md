# BUSINESS REPORT: Power Demand Forecasting in KSE (PSE)

---

## 1. Business Goal

The primary business objective of this project is to accurately predict short-term electrical power demand (1-3 days ahead) in the National Power System (KSE) based on real data from the Polish Power Grid (PSE).

Accurate power demand forecasting is the foundation of electricity market economics. It directly addresses key operational challenges:
* **Spinning Reserve Optimization**: Every megawatt of forecast error requires the activation of expensive intervention reserves or maintaining oversized spinning reserves in coal units. Accurate predictions help reduce these standby costs and lower CO2 emissions.
* **Balancing RES Generation**: The growth in photovoltaic capacity creates a daily net load valley (the "Duck Curve"), requiring high flexibility from balancing units to handle sharp net load peaks in the evening.
* **Price Risk Management**: Precise models allow energy trading companies to optimize volumes contracted on the Day-Ahead Market, minimizing their exposure to volatile Balancing Market prices.

---

## 2. Analysis Achievements and Results

The analysis and modeling phases were evaluated across 12 months of PSE data (`2025-12-13` to `2026-12-13`, 8,775 hourly observations) using 72-hour recursive multi-step forecasting against the weekly **Seasonal Naive (168h)** benchmark.

### Key Performance Metrics (12-Window Rolling CV & 72h Holdout Test)
* **XGBoost ML Regressor (12-Window Rolling CV, 72h Horizon)** achieved a mean **MAPE of 4.09% (+/- 3.10%)**, **MAE of 693.29 MW (+/- 439.51 MW)**, and **RMSE of 866.24 MW (+/- 515.33 MW)** ($R^2 = 0.72 \pm 0.60$).
* **Forecast Error Reduction**: Across all 12 rolling windows, XGBoost reduced mean forecast error by **25.1% (MAE)** and **23.2% (RMSE)** compared to the Seasonal Naive (168h) benchmark (MAE: **925.96 +/- 606.07 MW**, RMSE: **1128.37 +/- 802.37 MW**, MAPE: **5.54 +/- 4.25%**).
* **72h Out-of-Sample Holdout Test (`2026-12-10` to `2026-12-13`)**: XGBoost achieved **MAPE = 2.21%** (**MAE = 453.66 MW**, **RMSE = 572.69 MW**, $R^2 = 0.9623$, **MDA = 92.96%**), outperforming **SARIMAX(2,1,1)x(1,1,1,24)** (MAE = **1253.25 MW**, RMSE = **1640.44 MW**, MAPE = **6.34%**), while the Seasonal Naive (168h) baseline scored **MAE = 301.69 MW** (**RMSE = 381.57 MW**, MAPE = **1.47%**) on that stable winter week.

![Multi-Model Forecast Comparison](reports/figures/05_multi_model_forecast_comparison.png)

### Analytical Insights
* **Non-linear time relationships**: The Machine Learning model captured non-linear interactions between the time of day, the day of the week, and demand transitions across changing seasonal regimes, while the largest remaining error spikes occurred around public holidays (e.g., Easter Monday and May 1st) where neither model uses calendar holiday or weather inputs yet.
* **Key predictive drivers**:
  - Short-term thermodynamic and operational inertia of consumers (`demand_lag_1`) proved to be the most impactful feature (**58.29%** impact), followed by short-term momentum (`demand_lag_2`, **16.63%** impact).
  - The profile of the same day in the previous week (`demand_lag_168`) was the third strongest driver (**9.88%** impact), complemented by cyclical hour encodings (`hour_cos` at **3.58%** and `hour_sin` at **1.49%**).

![XGBoost Feature Importance](reports/figures/04_xgboost_feature_importance.png)

### Operational & Portfolio Impact
Across the 12 rolling evaluation windows, replacing the weekly 168h naive baseline with XGBoost lowers average forecast error by **232.67 MW (MAE)** and **262.13 MW (RMSE)** while cutting cross-window RMSE standard deviation from **802.37 MW** to **515.33 MW**. Lowering both average error and regime-shift volatility directly reduces unnecessary spinning reserve margins and Day-Ahead balancing exposure.

---

## 3. Operational Module

An operational demonstration module (`python -m src.future_forecast`) has been built to generate load trajectories for the next 48 hours ahead (origin `2026-12-13 14:00`) with **hour-of-day empirical 95% uncertainty intervals** (2.5th to 97.5th percentiles of out-of-sample rolling-CV residuals). This highlights critical daytime and morning ramp hours (e.g., `12:00` with rolling-CV MAE = **891.01 MW** and `08:00` with MAE = **861.15 MW**, compared to **443.21 MW** at `02:00`) where maintaining an asymmetric reserve buffer is recommended.

![Operational 48-Hour Forecast](reports/figures/07_future_forecast_48h.png)

---

**Report Author:** Marcin (@MarcinGoo)
