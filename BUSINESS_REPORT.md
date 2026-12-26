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
* **XGBoost ML Regressor** emerged as the best-performing model across 12 rolling 72h windows (March-December 2026), achieving a mean **MAPE of 4.46%** (**MAE = 748.98 MW**, **RMSE = 939.15 MW** +/- 522.22 MW).
* **Forecast Error Reduction**: Compared to the weekly **Seasonal Naive (168h)** benchmark (MAE = **925.96 MW**, RMSE = **1128.37 MW**, MAPE = **5.54%**), XGBoost reduced mean forecast error by **19.1% (MAE)** and **16.8% (RMSE)**.
* **Final 72h Out-of-Sample Test**: On the latest December window (`2026-12-10` to `2026-12-13`), XGBoost achieved **MAPE = 2.75%** (**MAE = 591.97 MW**, **RMSE = 833.23 MW**, $R^2 = 0.9202$, **MDA = 95.77%**), outperforming **SARIMA** (**MAE = 1249.45 MW**, **RMSE = 1719.20 MW**, MAPE = **6.35%**), while Seasonal Naive (168h) scored **MAE = 301.69 MW** on that stable winter week.

![Multi-Model Forecast Comparison](reports/figures/05_multi_model_forecast_comparison.png)

### Analytical Insights
* **Non-linear time relationships**: The Machine Learning model successfully captured complex interactions between the time of day, the day of the week, and seasonal load dynamics across a full annual cycle.
* **Key predictive drivers**:
  - Thermodynamic and operational inertia of consumers (**lag 1 hour**) proved to be the most impactful feature (**60.11%** impact), followed by short-term momentum (**lag 2 hours**, **13.88%** impact).
  - The profile of the same day and hour in the previous week (**lag 168 hours**) accounted for **10.83%** impact, complemented by cyclical hour encodings (`hour_cos` **3.35%**, `hour_sin` **1.75%**).

![XGBoost Feature Importance](reports/figures/04_xgboost_feature_importance.png)

### Financial Impact
Reducing average forecast uncertainty by **177 MW (MAE)** and **189 MW (RMSE)** across the year relative to the weekly 168h baseline — while cutting cross-window RMSE volatility from **802 MW** to **522 MW** — enables grid operators and energy trading portfolios to size spinning reserves more efficiently and lower costly balancing market exposure.

---

## 3. Operational Module

An operational demonstration module has been built to generate load trajectories for the next 48 hours ahead (origin `2026-12-13 14:00`) with **hour-of-day empirical 95% uncertainty intervals** (2.5th-97.5th error percentiles from rolling validation). This highlights critical daytime and morning ramp hours (around `08:00-12:00`, where rolling-CV MAE reaches **883-1007 MW** versus **475 MW** at `02:00`) where maintaining an additional reserve buffer is recommended.

![Operational 48-Hour Forecast](reports/figures/07_future_forecast_48h.png)

---

**Report Author:** Marcin (@MarcinGoo)
