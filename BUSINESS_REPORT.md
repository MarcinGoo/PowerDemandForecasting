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

The analysis and modeling phases were evaluated across 12 months of PSE data (`2025-12-13` to `2026-12-13`), yielding consistent accuracy gains over both linear and seasonal naive baselines.

### Key Performance Metrics (12-Window Rolling CV & 72h Test)
* **XGBoost ML Regressor**, across 12 rolling 72h windows (March-December 2026), achieved a mean **MAPE of 4.30%** (**MAE = 729.48 MW**, **RMSE = 892.90 MW** +/- 506.05 MW).
* **Forecast Error Reduction**: Compared to the weekly **Seasonal Naive (168h)** benchmark (MAE = **925.96 MW**, RMSE = **1128.37 MW**, MAPE = **5.54%**), XGBoost reduced mean forecast error by **21.2% (MAE)** and **20.9% (RMSE)**.
* **SARIMA** with a weekly cycle, trained on the full history, performs at the same level on these windows: **MAE = 731.82 MW**, **RMSE = 893.41 MW**, **MAPE = 4.21%**.
* **Final 72h Out-of-Sample Test**: On the latest December window (`2026-12-10` to `2026-12-13`), XGBoost achieved **MAPE = 1.82%** (**MAE = 377.27 MW**, **RMSE = 536.13 MW**, $R^2 = 0.9670$, **MDA = 97.18%**). On that stable winter week **SARIMA** (**MAE = 316.40 MW**, **RMSE = 379.66 MW**, MAPE = **1.49%**) and Seasonal Naive (168h) (**MAE = 301.69 MW**) were both more accurate.

![Multi-Model Forecast Comparison](reports/figures/05_multi_model_forecast_comparison.png)

### Analytical Insights
* **Non-linear time relationships**: The Machine Learning model successfully captured complex interactions between the time of day, the day of the week, and seasonal load dynamics across a full annual cycle.
* **Key predictive drivers**:
  - Thermodynamic and operational inertia of consumers (**lag 1 hour**) proved to be the most impactful feature (**42.33%** impact), followed by the same hour one week earlier (**lag 168 hours**, **15.90%** impact).
  - Short-term momentum (**lag 2 hours**) accounted for **12.98%** impact, complemented by the 6-hour rolling maximum (**7.38%**) and the previous day (**lag 24 hours**, **6.56%**).

![XGBoost Feature Importance](reports/figures/04_xgboost_feature_importance.png)

### Financial Impact
Reducing average forecast uncertainty by **196 MW (MAE)** and **235 MW (RMSE)** across the year relative to the weekly 168h baseline — while cutting cross-window RMSE volatility from **802 MW** to **506 MW** — enables grid operators and energy trading portfolios to size spinning reserves more efficiently and lower costly balancing market exposure.

---

## 3. Operational Module

An operational demonstration module has been built to generate load trajectories for the next 48 hours ahead (origin `2026-12-13 14:00`) with **hour-of-day empirical 95% uncertainty intervals** (2.5th-97.5th error percentiles from rolling validation). This highlights critical daytime and morning ramp hours (around `08:00-12:00`, where rolling-CV MAE reaches **837-935 MW** versus **461 MW** at `02:00`) where maintaining an additional reserve buffer is recommended.

![Operational 48-Hour Forecast](reports/figures/07_future_forecast_48h.png)

---

**Report Author:** Marcin (@MarcinGoo)
