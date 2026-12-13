import unittest
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge

from src.time_series_utils import (
    calculate_metrics,
    compute_hourly_quantile_intervals,
    compute_seasonal_naive_forecast,
    create_time_features,
    forecast_recursive,
    get_forecast_feature_columns,
    rolling_origin_cv,
)


def _make_sample_hourly_df(hours: int = 400) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=hours, freq="1h", name="dtime")
    t = np.arange(hours)
    demand = 16000.0 + 2500.0 * np.sin(2 * np.pi * t / 24.0) + 1000.0 * np.cos(2 * np.pi * t / 168.0)
    pv = np.maximum(0.0, 4000.0 * np.sin(2 * np.pi * (t % 24 - 6) / 24.0))
    wi = 1500.0 + 300.0 * np.cos(2 * np.pi * t / 48.0)
    jg = demand - pv - wi
    return pd.DataFrame(
        {
            "demand": demand,
            "pv": pv,
            "wi": wi,
            "jg": jg,
            "oze_total": pv + wi,
            "net_demand": demand - (pv + wi),
        },
        index=idx,
    )


class TestTimeSeriesUtils(unittest.TestCase):
    def test_feature_columns_exclude_leakage_and_res(self):
        df = _make_sample_hourly_df(300)
        df_feat = create_time_features(df, target_col="demand").dropna()
        feature_cols = get_forecast_feature_columns(df_feat, target_col="demand")

        forbidden = {
            "demand",
            "pv",
            "wi",
            "jg",
            "oze_total",
            "net_demand",
            "pv_lag_24",
            "wi_lag_1",
            "wi_lag_24",
        }
        self.assertTrue(forbidden.isdisjoint(set(feature_cols)))
        self.assertIn("demand_lag_168", feature_cols)
        self.assertIn("demand_roll_mean_24", feature_cols)

    def test_rolling_features_use_shift_one(self):
        df = _make_sample_hourly_df(250)
        df_feat = create_time_features(df, target_col="demand", lags=[1], rolling_windows=[6])
        ts = df.index[20]
        expected_mean = df["demand"].iloc[14:20].mean()
        self.assertAlmostEqual(df_feat.loc[ts, "demand_roll_mean_6"], expected_mean, places=6)

    def test_seasonal_naive_168h(self):
        df = _make_sample_hourly_df(300)
        horizon_idx = df.index[-72:]
        preds = compute_seasonal_naive_forecast(df["demand"], horizon_index=horizon_idx, seasonal_lag=168)
        expected = df["demand"].iloc[-72 - 168 : -168].to_numpy()
        self.assertEqual(len(preds), 72)
        self.assertTrue(np.allclose(preds.to_numpy(), expected))

    def test_calculate_metrics_known_values(self):
        y_true = np.array([100.0, 200.0, 300.0, 400.0])
        y_pred = np.array([110.0, 190.0, 310.0, 390.0])
        m = calculate_metrics(y_true, y_pred)
        self.assertEqual(m["MAE"], 10.0)
        self.assertEqual(m["RMSE"], 10.0)
        self.assertEqual(m["MDA [%]"], 100.0)
        self.assertGreater(m["R2"], 0.98)

    def test_forecast_recursive_produces_expected_horizon(self):
        df = _make_sample_hourly_df(300)
        df_feat = create_time_features(df, target_col="demand").dropna()
        feature_cols = get_forecast_feature_columns(df_feat, target_col="demand")

        class MeanModel:
            def predict(self, X):
                return np.full(len(X), 15000.0)

        preds = forecast_recursive(
            model=MeanModel(),
            history_df=df,
            horizon_hours=48,
            feature_cols=feature_cols,
            target_col="demand",
        )
        self.assertEqual(len(preds), 48)
        self.assertEqual(preds.index[0], df.index[-1] + pd.Timedelta(hours=1))
        self.assertTrue(np.allclose(preds.values, 15000.0))

    def test_compute_hourly_quantile_intervals(self):
        rows = []
        rng = np.random.default_rng(42)
        for h in range(24):
            scale = 100.0 + 20.0 * h
            for err in rng.normal(0.0, scale, size=30):
                rows.append({"hour": h, "error": err, "abs_error": abs(err)})
        res_df = pd.DataFrame(rows)
        q_df = compute_hourly_quantile_intervals(res_df, lower_q=0.025, upper_q=0.975)
        self.assertEqual(len(q_df), 24)
        self.assertEqual(list(q_df.index), list(range(24)))
        self.assertTrue((q_df["q_lower"] < q_df["q_upper"]).all())
        self.assertGreater(q_df.loc[23, "mae_mw"], q_df.loc[0, "mae_mw"])

    def test_rolling_origin_cv_returns_windows_and_residuals(self):
        df = _make_sample_hourly_df(900)
        df_feat = create_time_features(df, target_col="demand").dropna()
        feature_cols = get_forecast_feature_columns(df_feat, target_col="demand")
        cv_df, res_df = rolling_origin_cv(
            df=df,
            df_features=df_feat,
            feature_cols=feature_cols,
            model_factory=lambda: Ridge(alpha=1.0),
            horizon_hours=72,
            n_windows=3,
            min_train_hours=400,
            test_holdout_hours=72,
        )
        self.assertEqual(len(cv_df), 3)
        self.assertEqual(len(res_df), 3 * 72)
        self.assertIn("xgb_RMSE", cv_df.columns)
        self.assertIn("snaive_RMSE", cv_df.columns)


if __name__ == "__main__":
    unittest.main()
