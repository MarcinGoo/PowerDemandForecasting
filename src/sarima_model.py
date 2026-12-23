"""
SARIMA with a weekly cycle, trained on the full history.

A SARIMA with a 24-hour season cannot represent the difference between workdays and
weekends. Six ways of handling the weekly cycle are compared: none, calendar regressors
(day flags, or sine and cosine terms with a period of 168 hours) and a weekly difference,
where the model predicts the change against the same hour one week earlier. All of them
use only past demand and the calendar, so there is no look-ahead leakage.

The variant is chosen on the same 11 tuning windows as the XGBoost grid search. The
chosen one is then scored on the 12 evaluation windows and the final 72h test, next to
the previous model (last 60 days, no weekly cycle).

Run from repository root (about 25 minutes on 4 cores):
    python -m src.sarima_model
"""

import os

# One thread per worker process. This must be set before numpy is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.hyperparameter_tuning import DATA_PATH, HORIZON, MIN_TRAIN_HOURS, tuning_cutoffs
from src.time_series_utils import calculate_metrics

TUNING_PATH = "data/processed/sarima_tuning.csv"
EVALUATION_PATH = "data/processed/sarima_rolling_cv.csv"
WEEK_HOURS = 168


@dataclass(frozen=True)
class SarimaSpec:
    """`calendar` is None, "day_of_week", "weekend_shape" or "weekly_fourier"."""

    order: tuple = (2, 1, 1)
    seasonal_order: tuple = (1, 1, 1, 24)
    calendar: Optional[str] = None
    weekly_difference: bool = False
    train_hours: Optional[int] = None  # None = full history


CANDIDATES = {
    "no weekly cycle": SarimaSpec(),
    "day-of-week flags": SarimaSpec(calendar="day_of_week"),
    "weekend shape": SarimaSpec(calendar="weekend_shape"),
    "weekly sine/cosine, d=1": SarimaSpec(calendar="weekly_fourier"),
    "weekly sine/cosine, d=0": SarimaSpec(order=(2, 0, 1), calendar="weekly_fourier"),
    "weekly difference": SarimaSpec(order=(2, 0, 1), seasonal_order=(1, 0, 1, 24), weekly_difference=True),
}
PREVIOUS = {"previous: last 60 days, no weekly cycle": SarimaSpec(train_hours=60 * 24)}


def weekly_fourier_terms(index: pd.DatetimeIndex, harmonics: int = 6) -> pd.DataFrame:
    """Sine and cosine pairs of the hour of the week (0 = Monday 00:00)."""
    hour_of_week = np.asarray(index.dayofweek * 24 + index.hour)
    return pd.DataFrame(
        {
            f"week_{name}_{k}": func(2 * np.pi * k * hour_of_week / WEEK_HOURS)
            for k in range(1, harmonics + 1)
            for name, func in (("sin", np.sin), ("cos", np.cos))
        },
        index=index,
    )


def calendar_regressors(index: pd.DatetimeIndex, kind: Optional[str]) -> Optional[pd.DataFrame]:
    """Regressors built only from the date and hour."""
    if kind is None:
        return None
    if kind == "weekly_fourier":
        return weekly_fourier_terms(index)
    if kind == "day_of_week":
        return pd.DataFrame({f"day_{d}": (index.dayofweek == d).astype(float) for d in range(1, 7)}, index=index)
    if kind == "weekend_shape":
        angle = 2 * np.pi * index.hour / 24
        columns = {}
        for name, day in (("sat", 5), ("sun", 6)):
            flag = (index.dayofweek == day).astype(float)
            columns.update({name: flag, f"{name}_sin": flag * np.sin(angle), f"{name}_cos": flag * np.cos(angle)})
        return pd.DataFrame(columns, index=index)
    raise ValueError(f"Unknown calendar regressors: {kind}")


def fit_forecast(history: pd.Series, spec: SarimaSpec, horizon: int = HORIZON, alpha: float = 0.05):
    """Fits `spec` on `history` and returns (fitted model, forecast with lower and upper bounds)."""
    history = history.asfreq("h")
    future = pd.date_range(history.index[-1] + pd.Timedelta(hours=1), periods=horizon, freq="h", name=history.index.name)
    base = 0.0
    train = history
    if spec.weekly_difference:
        if horizon > WEEK_HOURS:
            raise ValueError("A weekly difference supports horizons up to 168 hours.")
        base = history.iloc[-WEEK_HOURS:].iloc[:horizon].to_numpy()
        train = history.diff(WEEK_HOURS).iloc[WEEK_HOURS:]
    if spec.train_hours:
        train = train.iloc[-spec.train_hours :]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = SARIMAX(
            train,
            exog=calendar_regressors(train.index, spec.calendar),
            order=spec.order,
            seasonal_order=spec.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=60)
        prediction = fitted.get_forecast(horizon, exog=calendar_regressors(future, spec.calendar))
    bounds = prediction.conf_int(alpha=alpha).to_numpy()
    forecast = pd.DataFrame(
        {
            "forecast": prediction.predicted_mean.to_numpy() + base,
            "lower": bounds[:, 0] + base,
            "upper": bounds[:, 1] + base,
        },
        index=future,
    )
    return fitted, forecast


def score_window(task: tuple) -> dict:
    """Error of one specification on the 72 hours that start at position `cut`."""
    name, spec, window, cut = task
    demand = pd.read_csv(DATA_PATH, index_col="dtime", parse_dates=True)["demand"]
    fitted, forecast = fit_forecast(demand.iloc[:cut], spec)
    actual = demand.iloc[cut : cut + HORIZON].to_numpy()
    metrics = calculate_metrics(actual, forecast["forecast"].to_numpy())
    return {
        "variant": name,
        "window": window,
        "val_start": forecast.index[0],
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "MAPE": metrics["MAPE [%]"],
        "coverage_95": float(np.mean((actual >= forecast["lower"]) & (actual <= forecast["upper"]))),
        "converged": bool(fitted.mle_retvals["converged"]),
    }


def score(specs: dict, windows: dict) -> pd.DataFrame:
    tasks = [(name, spec, window, int(cut)) for name, spec in specs.items() for window, cut in windows.items()]
    # Late windows have the longest history and take the longest, so they start first.
    tasks.sort(key=lambda task: -task[3])
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        rows = list(pool.map(score_window, tasks))
    return pd.DataFrame(rows).sort_values(["variant", "val_start"], ignore_index=True)


if __name__ == "__main__":
    n_hours = len(pd.read_csv(DATA_PATH, usecols=["dtime"]))

    tuning = score(CANDIDATES, dict(enumerate(tuning_cutoffs(n_hours), start=1)))
    tuning.to_csv(TUNING_PATH, index=False)
    ranking = tuning.groupby("variant")["MAE"].mean().sort_values()
    print(ranking.round(1).to_string())

    best = ranking.index[0]
    evaluation = dict(enumerate(np.linspace(MIN_TRAIN_HOURS, n_hours - 2 * HORIZON, num=12, dtype=int), start=1))
    evaluation["final"] = n_hours - HORIZON
    result = score({f"selected: {best}": CANDIDATES[best], **PREVIOUS}, evaluation)
    result.to_csv(EVALUATION_PATH, index=False)
    print(result[result["window"] != "final"].groupby("variant")[["MAE", "RMSE", "MAPE"]].mean().round(2).to_string())
    print(result[result["window"] == "final"].to_string(index=False))
