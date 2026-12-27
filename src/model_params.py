"""Settings of the final XGBoost model, selected on all tuning windows (src/hyperparameter_tuning.py)."""

XGB_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.03,
    "max_depth": 4,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "random_state": 42,
}
