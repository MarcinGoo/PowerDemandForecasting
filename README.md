# Power Demand Forecasting in KSE (PSE)

A Data Science and Time Series Forecasting project dedicated to short-term electrical power demand forecasting in the Polish Power System (KSE), using 12 months of historical transmission data (`2025-12-13` to `2026-12-13`, 8,775 hourly observations) from the Polish Power Grid (PSE).

> Detailed findings, diagnostics, and methodology: [BUSINESS_REPORT.md](BUSINESS_REPORT.md) | Concise summary and deployment roadmap: [reports/executive_summary.md](reports/executive_summary.md)

---

## Key Findings & Benchmark Results

* **Evaluation Setup**: Models are evaluated on true 72-hour recursive multi-step forecasting (no look-ahead leakage; contemporaneous RES and unforecasted RES lags are excluded) against a proper weekly **Seasonal Naive (168h)** benchmark ($Y_t = Y_{t-168}$).
* **12-Window Rolling-Origin Cross-Validation (March - December 2026, 72h Windows)**:
  * **XGBoost ML Regressor**: Mean **MAE = 693.29 +/- 439.51 MW**, **RMSE = 866.24 +/- 515.33 MW**, **MAPE = 4.09 +/- 3.10%**, **$R^2$ = 0.72 +/- 0.60**.
  * **Seasonal Naive (168h)**: Mean **MAE = 925.96 +/- 606.07 MW**, **RMSE = 1128.37 +/- 802.37 MW**, **MAPE = 5.54 +/- 4.25%**, **$R^2$ = 0.58 +/- 0.78**.
  * **Relative Improvement**: XGBoost reduces mean error across the year by **25.1% (MAE)** and **23.2% (RMSE)** compared to the weekly naive baseline, with lower variance across regimes.
* **72h Holdout Window (`2026-12-10` to `2026-12-13`)**:
  * **Seasonal Naive (168h)**: MAE = 301.69 MW, RMSE = 381.57 MW, MAPE = 1.47%, $R^2$ = 0.9833.
  * **XGBoost ML Regressor**: MAE = 453.66 MW, RMSE = 572.69 MW, MAPE = 2.21%, $R^2$ = 0.9623.
  * **SARIMAX(2,1,1)x(1,1,1,24)** (60-day window + exogenous RES): MAE = 1253.25 MW, RMSE = 1640.44 MW, MAPE = 6.34%, $R^2$ = 0.6909.
* **Uncertainty Quantification**: The 48-hour operational demonstration forecast uses empirical **hour-of-day 95% error quantiles** (2.5th and 97.5th percentiles from rolling-origin out-of-sample residuals) rather than a constant $\pm 1.96 \times \text{RMSE}$ band, reflecting higher midday/evening forecast variance (`891 MW` MAE at 12:00 vs `443 MW` at 02:00).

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
│       ├── predictions_sarimax.csv                # 72h holdout: actual, SNaive 168h, SARIMAX
│       ├── predictions_xgboost.csv                # 72h holdout: actual, XGBoost recursive
│       └── future_forecast_48h.csv                # 48h demonstration forecast with hourly bounds
├── notebooks/
│   ├── 01_data_acquisition_and_eda.ipynb          # EDA, Duck Curve, STL decomposition, ADF/KPSS tests
│   ├── 02_sarimax_modeling.ipynb                  # statsmodels SARIMAX (60d window) + SNaive 168h + diagnostics
│   ├── 03_xgboost_modeling.ipynb                  # Leak-free features + 12-window rolling CV + XGBoost
│   └── 04_model_comparison_and_insights.ipynb     # Model comparison, hourly error quantiles & 48h forecast
├── reports/
│   ├── executive_summary.md                       # Concise executive summary and deployment roadmap
│   └── figures/                                   # High-resolution plots (PNG)
├── src/
│   ├── __init__.py
│   ├── data_fetcher.py                            # PSE API ingestion with TLS verification & DST handling
│   ├── future_forecast.py                         # 48h operational demonstration forecast generator
│   ├── time_series_utils.py                       # Stationarity/residual tests, rolling CV, metrics, features
│   └── visualization.py                           # Diagnostic, CV stability, and forecast plots
├── tests/
│   └── test_forecasting.py                        # Unit tests for features, metrics, CV, and quantiles
├── BUSINESS_REPORT.md                             # Full analytical report and findings
├── README.md
└── requirements.txt
```

---

## How to Run

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Fetch 12 months of PSE historical data**:
   ```bash
   python -m src.data_fetcher --days 400 --start-date 2025-12-13
   ```

3. **Run the notebooks in chronological order**:
   * `notebooks/01_data_acquisition_and_eda.ipynb` (generates `data/processed/pse_hourly_data.csv` and EDA figures)
   * `notebooks/02_sarimax_modeling.ipynb` (fits `SARIMAX` on a 60-day window and evaluates `Seasonal Naive 168h`)
   * `notebooks/03_xgboost_modeling.ipynb` (runs 12-window rolling-origin CV, saves hourly error quantiles, trains XGBoost)
   * `notebooks/04_model_comparison_and_insights.ipynb` (compares models and runs the 48h operational demonstration)

4. **Run the 48h operational demonstration module standalone**:
   ```bash
   python -m src.future_forecast
   ```

5. **Run unit tests**:
   ```bash
   python -m unittest discover -s tests -v
   ```

---

## Author

**Marcin**
* GitHub: [@MarcinGoo](https://github.com/MarcinGoo)
