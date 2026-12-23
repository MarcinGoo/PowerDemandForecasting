"""
Grid search for the XGBoost model.

Each setting is scored on 11 tuning windows of 72h placed midway between the 12
evaluation windows, so tuning and evaluation never share a target hour. The final
72h test is not used. Every score is the mean MAE over all tuning windows and three
random seeds, using the same recursive 72h forecast as the evaluation. The best setting
is then checked on the 12 evaluation windows with 10 seeds.

Run from repository root:
    python -m src.hyperparameter_tuning
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.robustness_checks import evaluate_seeds
from src.time_series_utils import (
    create_time_features,
    forecast_recursive,
    get_forecast_feature_columns,
)

DATA_PATH = "data/processed/pse_hourly_data.csv"
OUTPUT_PATH = "data/processed/xgb_grid_search.csv"
WINNER_PATH = "data/processed/xgb_grid_winner_evaluation.csv"
HORIZON = 72
MIN_TRAIN_HOURS = 2160
SEEDS = (0, 1, 2)
GRID = {
    "max_depth": [3, 5, 7],
    "learning_rate": [0.03, 0.05, 0.1],
    "n_estimators": [200, 300, 500],
}


def tuning_cutoffs(n_hours: int) -> np.ndarray:
    """Start positions of the tuning windows: midpoints between the evaluation windows."""
    evaluation = np.linspace(MIN_TRAIN_HOURS, n_hours - 2 * HORIZON, num=12, dtype=int)
    return (evaluation[:-1] + evaluation[1:]) // 2


def make_model(setting: dict, seed: int) -> XGBRegressor:
    return XGBRegressor(**setting, subsample=0.85, colsample_bytree=0.85, random_state=seed, n_jobs=1)


def score_setting(setting: dict) -> list[dict]:
    """MAE of one setting for every tuning window and seed."""
    df = pd.read_csv(DATA_PATH, index_col="dtime", parse_dates=True)
    features = create_time_features(df).dropna()
    cols = get_forecast_feature_columns(features)
    rows = []
    for window, cut in enumerate(tuning_cutoffs(len(df)), start=1):
        train = features.loc[: df.index[cut - 1]]
        actual = df["demand"].iloc[cut : cut + HORIZON]
        for seed in SEEDS:
            model = make_model(setting, seed).fit(train[cols], train["demand"])
            pred = forecast_recursive(model, df.iloc[:cut], HORIZON, cols)
            rows.append({
                **setting,
                "window": window,
                "val_start": actual.index[0],
                "seed": seed,
                "mae": round(float(np.abs(actual.to_numpy() - pred.to_numpy()).mean()), 2),
            })
    return rows


def evaluate_winner(scores: pd.DataFrame) -> pd.DataFrame:
    """Best grid setting on the 12 evaluation windows and the final test, 10 seeds."""
    best = summarise(scores).iloc[0]
    setting = {
        "max_depth": int(best["max_depth"]),
        "learning_rate": float(best["learning_rate"]),
        "n_estimators": int(best["n_estimators"]),
    }
    df = pd.read_csv(DATA_PATH, index_col="dtime", parse_dates=True)
    return evaluate_seeds(df, lambda seed: make_model(setting, seed)).assign(**setting)


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean MAE per setting, best first."""
    return (
        scores.groupby(list(GRID))["mae"].mean().rename("mean_mae").reset_index()
        .sort_values("mean_mae", ignore_index=True)
    )


if __name__ == "__main__":
    settings = [dict(zip(GRID, values)) for values in product(*GRID.values())]
    with ProcessPoolExecutor() as pool:
        scores = pd.DataFrame([row for rows in pool.map(score_setting, settings) for row in rows])
    scores.to_csv(OUTPUT_PATH, index=False)
    print(summarise(scores).round({"mean_mae": 1}).to_string())

    winner = evaluate_winner(scores)
    winner.to_csv(WINNER_PATH, index=False)
    print(winner[["cv_mae", "holdout_mae"]].describe().round(1).to_string())
