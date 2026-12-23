# Executive Summary: KSE Short-Term Power Demand Forecasting

> Full empirical tables, residual diagnostics, and plots are available in [BUSINESS_REPORT.md](../BUSINESS_REPORT.md).

---

## 1. Summary of Outcomes

* **Dataset Scope**: 12 months of PSE national grid telemetry (`2025-12-13` to `2026-12-13`, 8,775 hourly observations) resampled from 15-minute records, with DST transition handling and exclusion of unpublished trailing rows.
* **Benchmarking Rigor**: Replaced the 24-hour naive baseline with a proper weekly **Seasonal Naive (168h)** benchmark and evaluated 72-hour recursive forecasts across **12 non-overlapping rolling-origin windows** (March - December 2026).
* **Rolling-Origin Accuracy (12 x 72h Windows)**:
  * **XGBoost ML**: Mean **MAE = 729.48 +/- 440.79 MW**, **RMSE = 892.90 +/- 506.05 MW**, **MAPE = 4.30 +/- 3.07%**.
  * **SARIMA** (weekly cycle, full history): Mean **MAE = 731.82 +/- 503.60 MW**, **RMSE = 893.41 +/- 554.99 MW**, **MAPE = 4.21 +/- 3.22%**, level with XGBoost.
  * **Seasonal Naive (168h)**: Mean **MAE = 925.96 +/- 606.07 MW**, **RMSE = 1128.37 +/- 802.37 MW**, **MAPE = 5.54 +/- 4.25%**.
  * **Net Improvement**: **-21.2% MAE** and **-20.9% RMSE** across the multi-window annual evaluation, with substantially lower error volatility (seed 42; the 10-seed mean MAE is 741.8 MW, -19.9%).
* **72h Holdout Snapshot (`2026-12-10` to `2026-12-13`)**: On a single stable winter week, Seasonal Naive (168h) scored `MAE = 301.69 MW` (`RMSE = 381.57 MW`), XGBoost scored `MAE = 377.27 MW` (`RMSE = 536.13 MW`, $R^2 = 0.9670$), and SARIMA (weekly difference, full history) scored `MAE = 316.40 MW` (`RMSE = 379.66 MW`).
* **Operational Uncertainty Bands**: The 48-hour demonstration forecast (`2026-12-13 15:00` origin) applies hour-of-day **2.5%-97.5% empirical residual quantiles** from rolling CV rather than a constant variance band, reflecting daytime MAE near `837-935 MW` (`08:00-12:00`) versus `451-497 MW` overnight (`01:00-03:00`).

---

## 2. Current Model Limitations & Next Engineering Steps

The largest error spikes in rolling CV coincide with public holidays (Easter Monday in April, May 1st) and seasonal temperature/daylight transitions, because the current feature set relies solely on historical demand lags and calendar encodings.

Recommended next phases before production deployment:
1. **Exogenous Weather & Holiday Calendar Integration**: Add historical/forecast air temperature (e.g. Open-Meteo) and Polish public holiday / bridge-day indicators to address holiday and heating/cooling regime shifts.
2. **Scheduled Retraining & Monitoring**: Automate daily PSE API ingestion, weekly rolling retraining, and drift tracking on out-of-sample MAE/MAPE by hour of day.
3. **Direct Multi-Horizon or Quantile Models**: Evaluate direct quantile regression (LightGBM/XGBoost pinball loss) per forecast lead time (`h = 1..72`) to complement empirical residual quantile bands.

---

**Report Author:** Marcin (@MarcinGoo)
