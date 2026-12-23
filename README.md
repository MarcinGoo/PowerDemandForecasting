# Power Demand Forecasting in KSE (PSE)

A Data Science and Time Series Forecasting project dedicated to short-term electrical power demand forecasting in the Polish Power System (KSE), using 12 months of historical transmission data (`2025-12-13` to `2026-12-13`, 8,775 hourly observations) from the Polish Power Grid (PSE).

> Detailed findings, diagnostics, and methodology: [BUSINESS_REPORT.md](BUSINESS_REPORT.md) | Concise summary and deployment roadmap: [reports/executive_summary.md](reports/executive_summary.md)

---

## Key Findings & Benchmark Results

* **Evaluation Setup**: Models are evaluated on true 72-hour recursive multi-step forecasting (no look-ahead leakage; contemporaneous RES and unforecasted RES lags are excluded) against a proper weekly **Seasonal Naive (168h)** benchmark ($Y_t = Y_{t-168}$).
* **12-Window Rolling-Origin Cross-Validation (March - December 2026, 72h Windows)**:
  * **XGBoost ML Regressor**: Mean **MAE = 729.48 +/- 440.79 MW**, **RMSE = 892.90 +/- 506.05 MW**, **MAPE = 4.30 +/- 3.07%**, **$R^2$ = 0.73 +/- 0.53**.
  * **Seasonal Naive (168h)**: Mean **MAE = 925.96 +/- 606.07 MW**, **RMSE = 1128.37 +/- 802.37 MW**, **MAPE = 5.54 +/- 4.25%**, **$R^2$ = 0.58 +/- 0.78**.
  * **Relative Improvement**: XGBoost reduces mean error across the year by **21.2% (MAE)** and **20.9% (RMSE)** compared to the weekly naive baseline, with lower variance across regimes (notebook run, seed 42).
  * **Seed Robustness**: Over 10 random seeds the mean MAE is **741.8 MW** (range 691.9-776.5), a **19.9%** reduction versus the weekly naive baseline.
  * **SARIMA on the Same Windows**: Mean **MAE = 731.82 +/- 503.60 MW**, **RMSE = 893.41 +/- 554.99 MW**, **MAPE = 4.21 +/- 3.22%**. This is a **21.0%** lower MAE than the weekly naive baseline (better in 11 of 12 windows) and level with XGBoost.
  * **Weekly Cycle in SARIMA**: Six variants were compared on the 11 tuning windows, all trained on the full history. The weekly difference was best (636.5 MW), against 1398.9 MW without a weekly cycle. The earlier version (last 60 days, no weekly cycle) had a mean MAE of 1786.4 MW on the 12 evaluation windows.
  * **Hyperparameter Grid Search**: 27 settings were scored on 11 separate tuning windows. The best one (depth 5, learning rate 0.1, 300 trees) scored 622.1 MW there versus 676.5 MW for the current setting, but its lead came from a single window. On the 12 evaluation windows it was worse (810.1 versus 741.8 MW over 10 seeds), so the current setting was kept.
  * **Holiday Sensitivity**: Two public-holiday flags lower the 10-seed mean MAE to **652.0 MW**, mostly in the Easter and early-May windows. They are not part of the main model.
* **72h Holdout Window (`2026-12-10` to `2026-12-13`)**:
  * **Seasonal Naive (168h)**: MAE = 301.69 MW, RMSE = 381.57 MW, MAPE = 1.47%, $R^2$ = 0.9833.
  * **XGBoost ML Regressor**: MAE = 377.27 MW, RMSE = 536.13 MW, MAPE = 1.82%, $R^2$ = 0.9670.
  * **SARIMA(2,0,1)x(1,0,1,24)** on the weekly difference (full history, demand only): MAE = 316.40 MW, RMSE = 379.66 MW, MAPE = 1.49%, $R^2$ = 0.9834.
* **Uncertainty Quantification**: The 48-hour operational demonstration forecast uses empirical **hour-of-day 95% error quantiles** (2.5th and 97.5th percentiles from rolling-origin out-of-sample residuals) rather than a constant $\pm 1.96 \times \text{RMSE}$ band, reflecting higher midday/evening forecast variance (`935 MW` MAE at 12:00 vs `461 MW` at 02:00). The bands cover 94.4% of the errors they were estimated from, but only about 88% in windows left out of the estimation. SARIMA computes its own 95% intervals: they cover 97.8% of the hours in the 12 windows, but only 76.4% on 1-3 May.

---

## Project Structure

```text
PowerDemandForecasting/
├── data/
│   ├── raw/
│   │   └── pse_energy_data.csv                    # 15-min historical data from PSE API (12 months)
│   └── processed/
│       ├── pse_hourly_data.csv                    # 1h resampled time series (8,775 hours)
│       ├── rolling_cv_metrics.csv                 # 12-window rolling-origin CV metrics
│       ├── hourly_error_quantiles.csv             # Per-hour empirical 2.5% / 97.5% error quantiles
│       ├── predictions_sarimax.csv                # 72h holdout: actual, SNaive 168h, SARIMA
│       ├── predictions_xgboost.csv                # 72h holdout: actual, XGBoost recursive
│       ├── xgb_seed_robustness.csv                # XGBoost results for 10 random seeds
│       ├── xgb_grid_search.csv                    # Grid search: MAE per setting, tuning window and seed
│       ├── xgb_grid_winner_evaluation.csv         # Best grid setting on the 12 CV windows, 10 random seeds
│       ├── sarima_tuning.csv                      # Six SARIMA variants on the 11 tuning windows
│       ├── sarima_rolling_cv.csv                  # Selected and previous SARIMA on the 12 CV windows and holdout
│       ├── holiday_sensitivity.csv                # XGBoost with holiday flags, 10 random seeds
│       └── future_forecast_48h.csv                # 48h demonstration forecast with hourly bounds
├── notebooks/
│   ├── 01_data_acquisition_and_eda.ipynb          # EDA, Duck Curve, STL decomposition, ADF/KPSS tests
│   ├── 02_sarimax_modeling.ipynb                  # statsmodels SARIMA with weekly cycle + SNaive 168h + diagnostics
│   ├── 03_xgboost_modeling.ipynb                  # Leak-free features + 12-window rolling CV + XGBoost
│   └── 04_model_comparison_and_insights.ipynb     # Model comparison, hourly error quantiles & 48h forecast
├── reports/
│   ├── executive_summary.md                       # Concise executive summary and deployment roadmap
│   └── figures/                                   # High-resolution plots (PNG)
├── src/
│   ├── __init__.py
│   ├── data_fetcher.py                            # PSE API ingestion with TLS verification & DST handling
│   ├── holiday_sensitivity.py                     # Optional check: public-holiday flags in XGBoost
│   ├── hyperparameter_tuning.py                   # XGBoost grid search on separate tuning windows
│   ├── robustness_checks.py                       # 10-seed XGBoost and interval coverage
│   ├── sarima_model.py                            # SARIMA variants with a weekly cycle: selection and scoring
│   ├── future_forecast.py                         # 48h operational demonstration forecast generator
│   ├── time_series_utils.py                       # Stationarity/residual tests, rolling CV, metrics, features
│   └── visualization.py                           # Diagnostic, CV stability, and forecast plots
├── tests/
│   ├── test_sarima_model.py                       # Unit tests for the SARIMA weekly cycle
│   └── test_forecasting.py                        # Unit tests for features, metrics, CV, and quantiles
├── BUSINESS_REPORT.md                             # Full analytical report and findings
├── README.md
└── requirements.txt
```

---

## Reproducing the Results

Python 3.13. `requirements.txt` pins the exact versions used.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
python -m src.robustness_checks      # 10-seed XGBoost and interval coverage
python -m src.sarima_model           # SARIMA selection and scoring, about 25 minutes on 4 cores
python -m src.hyperparameter_tuning  # XGBoost grid search, about 6 minutes on 4 cores
python -m src.holiday_sensitivity    # optional holiday check
```

Then run notebooks 01 to 04 in order.

---

## Author

**Marcin**
* GitHub: [@MarcinGoo](https://github.com/MarcinGoo)
