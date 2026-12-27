"""
Grid search for the XGBoost model.

Every setting is scored with the recursive 72h forecast on 19 tuning windows and
three random seeds:
  - 8 windows in February and March, before the first evaluation window,
  - 11 windows placed midway between the 12 evaluation windows.
The tuning windows share no hour with the 12 evaluation windows or the final 72h test.

The settings are selected separately before each evaluation window with
select_params, which uses only tuning windows that ended before that window starts.

Run from repository root:
    python -m src.hyperparameter_tuning
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.model_params import XGB_PARAMS
from src.time_series_utils import create_time_features, get_forecast_feature_columns

DATA_PATH = "data/processed/pse_hourly_data.csv"
OUTPUT_PATH = "data/processed/xgb_grid_search.csv"
HORIZON = 72
MIN_TRAIN_HOURS = 2160
SEEDS = (42, 1, 2)
LAGS = (1, 2, 3, 24, 48, 168)
ROLLING_WINDOWS = (6, 24, 168)
MAX_DEPTH = (3, 4, 5, 6, 8)
LEARNING_RATE = (0.01, 0.03, 0.05, 0.1)
N_ESTIMATORS = (100, 200, 300, 500)
GRID_COLS = ["max_depth", "learning_rate", "n_estimators"]


def evaluation_cutoffs(n_hours: int) -> np.ndarray:
    """Start positions of the 12 evaluation windows used in rolling_origin_cv."""
    return np.linspace(MIN_TRAIN_HOURS, n_hours - 2 * HORIZON, num=12, dtype=int)


def tuning_cutoffs(n_hours: int) -> list[int]:
    """Start positions of the 19 tuning windows."""
    evaluation = evaluation_cutoffs(n_hours)
    early = [MIN_TRAIN_HOURS - HORIZON - 120 * i for i in range(8)][::-1]
    between = ((evaluation[:-1] + evaluation[1:]) // 2).tolist()
    cutoffs = early + between
    blocked = [*evaluation.tolist(), n_hours - HORIZON]
    if any(abs(c - b) < HORIZON for c in cutoffs for b in blocked):
        raise ValueError("Tuning windows overlap evaluation windows.")
    return cutoffs


def score(job: tuple) -> list[dict]:
    """
    MAE of one depth, learning rate and seed on one tuning window, for every tree count.
    The model is trained once with the largest tree count; smaller counts use its first trees.
    Lag and rolling features are updated in numpy for speed and match create_time_features.
    """
    depth, rate, seed, cut = job
    df = pd.read_csv(DATA_PATH, index_col="dtime", parse_dates=True)
    features = create_time_features(df)
    cols = get_forecast_feature_columns(features)
    X, y = features[cols].to_numpy(dtype=float), df["demand"].to_numpy()
    pos = {c: i for i, c in enumerate(cols)}
    lag_idx = [pos[f"demand_lag_{lag}"] for lag in LAGS]
    roll_idx = {w: [pos[f"demand_roll_{s}_{w}"] for s in ("mean", "std", "min", "max")] for w in ROLLING_WINDOWS}

    first = max(LAGS)
    params = {**XGB_PARAMS, "max_depth": depth, "learning_rate": rate, "random_state": seed,
              "n_estimators": max(N_ESTIMATORS), "n_jobs": 1}
    booster = XGBRegressor(**params).fit(X[first:cut], y[first:cut]).get_booster()

    rows = []
    for trees in N_ESTIMATORS:
        history = np.concatenate([y[cut - first : cut], np.empty(HORIZON)])
        for step in range(HORIZON):
            n = first + step
            x = X[cut + step].copy()
            x[lag_idx] = [history[n - lag] for lag in LAGS]
            for w, idx in roll_idx.items():
                past = history[n - w : n]
                x[idx] = [past.mean(), past.std(ddof=1), past.min(), past.max()]
            history[n] = booster.inplace_predict(x.reshape(1, -1), iteration_range=(0, trees))[0]
        mae = np.abs(y[cut : cut + HORIZON] - history[first:]).mean()
        rows.append({"max_depth": depth, "learning_rate": rate, "n_estimators": trees,
                     "val_start": df.index[cut], "seed": seed, "mae": round(float(mae), 2)})
    return rows


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean MAE per setting over the given tuning windows and seeds, best first."""
    return scores.groupby(GRID_COLS)["mae"].mean().reset_index().sort_values("mae", ignore_index=True)


def select_params(scores: pd.DataFrame, forecast_start: pd.Timestamp) -> tuple[dict, int]:
    """
    Best settings for a forecast that starts at `forecast_start`, and the number of tuning
    windows used. Only windows that ended before `forecast_start` are used (no look-ahead).
    """
    window_end = pd.to_datetime(scores["val_start"]) + pd.Timedelta(hours=HORIZON)
    past = scores[window_end <= pd.Timestamp(forecast_start)]
    if past.empty:
        raise ValueError(f"No tuning window ended before {forecast_start}.")
    best = summarise(past).iloc[0]
    params = {
        **XGB_PARAMS,
        "max_depth": int(best["max_depth"]),
        "learning_rate": float(best["learning_rate"]),
        "n_estimators": int(best["n_estimators"]),
    }
    return params, past["val_start"].nunique()


if __name__ == "__main__":
    n_hours = len(pd.read_csv(DATA_PATH))
    jobs = list(product(MAX_DEPTH, LEARNING_RATE, SEEDS, tuning_cutoffs(n_hours)))
    with ProcessPoolExecutor() as pool:
        scores = pd.DataFrame([row for rows in pool.map(score, jobs, chunksize=4) for row in rows])
    scores.sort_values(GRID_COLS + ["val_start", "seed"]).to_csv(OUTPUT_PATH, index=False)
    print(summarise(scores).head(10).round({"mae": 1}).to_string())
