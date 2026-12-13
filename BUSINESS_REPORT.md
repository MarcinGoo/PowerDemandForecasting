# BUSINESS REPORT: Power Demand Forecasting in KSE (PSE)

---

## 1. Business Goal

The objective of this project is to forecast short-term electrical power demand (1 to 3 days ahead) in the Polish National Power System (KSE) using 12 months of historical data from the Polish Power Grid (PSE) covering `2025-12-13` through `2026-12-13` (8,775 hourly observations).

Reliable multi-day demand forecasting supports:
* **Spinning Reserve Scheduling**: Reducing large forecast swings lowers the need for costly reactive balancing interventions.
* **RES Integration & Net Load Ramping**: Across the 12-month dataset, gross demand averages `20,317 MW` at 12:00 while solar PV (`7,747 MW`) and wind (`2,046 MW`) push net demand down to `10,523 MW`, followed by an average `+7,203 MW` net-load ramp into the `20:00` evening peak (`17,726 MW`).
* **Day-Ahead Market Positioning**: Quantifying uncertainty by hour of day enables asymmetric reserve sizing during ramp hours instead of applying a uniform safety margin across all 24 hours.

---

## 2. Evaluation Methodology

To prevent optimistic single-window bias and data leakage:
1. **Leak-Free Feature Engineering**: All rolling statistics (`6h`, `24h`, `168h`) use `shift(1)`. Contemporaneous grid measurements (`pv`, `wi`, `jg`, `oze_total`, `net_demand`) and unforecasted RES lags (`pv_lag_24`, `wi_lag_1`, `wi_lag_24`) are excluded from XGBoost inference.
2. **True 72-Hour Recursive Forecasting**: Multi-day forecasts feed each predicted hour back into the lag and rolling buffers over the full 72-hour horizon.
3. **Proper Weekly Benchmark**: The baseline is **Seasonal Naive (168h)** ($Y_t = Y_{t-168}$), matching the exact day of week and hour from the previous week rather than repeating the previous 24 hours across a weekend boundary.
4. **Rolling-Origin Cross-Validation**: Beyond a single 72h holdout test window, XGBoost and Seasonal Naive (168h) are evaluated across **12 non-overlapping 72h windows** spanning March through December 2026 (minimum 90 days of prior training history).

---

## 3. Empirical Results

### 3.1 Rolling-Origin Cross-Validation (12 x 72h Windows)

| Model | MAE [MW] (Mean +/- Std) | MAE Range [MW] | RMSE [MW] (Mean +/- Std) | MAPE [%] (Mean +/- Std) | $R^2$ (Mean +/- Std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Seasonal Naive (168h)** | 925.96 +/- 606.07 | 348.05 - 2133.86 | 1128.37 +/- 802.37 | 5.54 +/- 4.25 | 0.58 +/- 0.78 |
| **XGBoost ML (72h Recursive)** | **693.29 +/- 439.51** | **239.98 - 1857.01** | **866.24 +/- 515.33** | **4.09 +/- 3.10** | **0.72 +/- 0.60** |

* **Cross-Window Improvement**: Across all 12 windows, XGBoost reduces mean error by **25.1% in MAE** and **23.2% in RMSE** relative to the weekly Seasonal Naive (168h) baseline, while cutting cross-window RMSE standard deviation from `802.37 MW` to `515.33 MW`.
* **Regime Sensitivity & Known Limitations**: Performance varies strongly by calendar regime. In stable late-summer or winter weeks (e.g. August 31 window: `MAE = 239.98 MW`), errors are low. During spring holiday transitions without explicit holiday or weather features (April 6 Easter Monday window: `XGBoost RMSE = 1410.86 MW` vs `SNaive RMSE = 3067.83 MW`; May 1 holiday window: `XGBoost MAE = 1857.01 MW` vs `SNaive MAE = 2133.86 MW`), both calendar-lag models experience elevated error.

![Rolling-Origin CV Stability](reports/figures/08_rolling_cv_stability.png)

### 3.2 Final 72h Holdout Test Window (`2026-12-10 15:00` - `2026-12-13 14:00`)

| Model | RMSE [MW] | MAE [MW] | MAPE [%] | WAPE [%] | $R^2$ | MDA [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Seasonal Naive (168h Benchmark)** | 381.57 | 301.69 | 1.47 | 1.43 | 0.9833 | 100.00 |
| **SARIMAX(2,1,1)x(1,1,1,24) (60d Window + RES)** | 1640.44 | 1253.25 | 6.34 | 5.96 | 0.6909 | 90.14 |
| **XGBoost ML Regressor (72h Recursive)** | 572.69 | 453.66 | 2.21 | 2.16 | 0.9623 | 92.96 |

* **Why Single-Window Results Differ from Annual CV**: On this calm early-December week without holidays or sudden load shifts, `Seasonal Naive (168h)` tracks the previous week closely (`MAE = 301.69 MW`), outperforming both `XGBoost` (`453.66 MW`) and `SARIMAX` (`1253.25 MW`). This underscores why single-window holdouts should never be reported in isolation without rolling-origin validation.
* **Why SARIMAX Underperforms**: With a single diurnal seasonal period ($s=24$), `SARIMAX(2,1,1)x(1,1,1,24)` cannot encode the 168-hour weekly weekday-to-weekend drop. Residual diagnostics confirm remaining autocorrelation (Ljung-Box $p = 7.51 \times 10^{-5}$) and heteroscedasticity (Engle ARCH $p = 1.28 \times 10^{-6}$).

![Multi-Model Forecast Comparison](reports/figures/05_multi_model_forecast_comparison.png)

### 3.3 Feature Importance & Hour-of-Day Error Profile

* **Top Predictive Drivers (XGBoost Gain)**:
  1. `demand_lag_1`: **58.29%**
  2. `demand_lag_2`: **16.63%**
  3. `demand_lag_168`: **9.88%**
  4. `hour_cos`: **3.58%**
  5. `demand_roll_max_6`: **2.43%**
  6. `hour_sin`: **1.49%**
* **Diurnal Heteroscedasticity**: Across the 12 rolling windows, XGBoost out-of-sample MAE is lowest during overnight hours (`443.21 MW` at `02:00`, `445.72 MW` at `03:00`) and highest during daytime activity and midday peaks (`891.01 MW` at `12:00`, `861.15 MW` at `08:00`, `850.85 MW` at `10:00`).

![XGBoost Feature Importance](reports/figures/04_xgboost_feature_importance.png)

![Hourly Error Distribution](reports/figures/06_hourly_error_distribution.png)

---

## 4. Operational 48-Hour Demonstration Forecast

The operational module (`python -m src.future_forecast`) trains the final XGBoost model on all 8,775 hourly observations and produces a 48-hour recursive demonstration forecast starting from the latest available observation (`2026-12-13 14:00`).

Instead of a constant $\pm 1.96 \times \text{RMSE}$ band, uncertainty intervals are derived from the **empirical 2.5th and 97.5th percentiles of out-of-sample rolling-CV residuals for each hour of day**, capturing both diurnal heteroscedasticity and asymmetric downside risk during daytime/evening hours.

![Operational 48-Hour Demonstration Forecast](reports/figures/07_future_forecast_48h.png)

---

**Report Author:** Marcin (@MarcinGoo)
