"""
Sensitivity analysis: what do Polish public holidays add to the XGBoost model?

Standalone check. The main model, notebooks and figures do not depend on this file.

Run from repository root:
    python -m src.holiday_sensitivity
"""

import holidays
import pandas as pd

from src.robustness_checks import DATA_PATH, evaluate_seeds, make_xgb

PL_HOLIDAYS = holidays.Poland(years=range(2025, 2028))


def add_holiday_features(X: pd.DataFrame) -> pd.DataFrame:
    """Adds two flags known in advance: is the hour, or the same hour a week earlier, on a holiday."""
    return X.assign(
        is_holiday=[int(d in PL_HOLIDAYS) for d in X.index.date],
        is_holiday_lag_168=[int(d in PL_HOLIDAYS) for d in (X.index - pd.Timedelta(hours=168)).date],
    )


class HolidayXGB:
    """The main XGBoost model with the two holiday flags added to its inputs."""

    def __init__(self, seed: int):
        self.model = make_xgb(seed)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HolidayXGB":
        self.model.fit(add_holiday_features(X), y)
        return self

    def predict(self, X: pd.DataFrame):
        return self.model.predict(add_holiday_features(X))


if __name__ == "__main__":
    data = pd.read_csv(DATA_PATH, index_col="dtime", parse_dates=True)
    result = evaluate_seeds(data, HolidayXGB)
    result.to_csv("data/processed/holiday_sensitivity.csv", index=False)
    print(result.iloc[:, :8].describe().loc[["mean", "std", "min", "max"]].round(3).to_string())
