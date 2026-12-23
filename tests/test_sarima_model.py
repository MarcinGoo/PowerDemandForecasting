import unittest

import numpy as np
import pandas as pd

from src.sarima_model import SarimaSpec, calendar_regressors, fit_forecast


class TestSarimaModel(unittest.TestCase):
    def test_weekly_terms_repeat_every_week(self):
        index = pd.date_range("2026-01-05", periods=2 * 168, freq="h")
        terms = calendar_regressors(index, "weekly_fourier").to_numpy()
        self.assertEqual(terms.shape[1], 12)
        np.testing.assert_allclose(terms[:168], terms[168:])

    def test_weekly_difference_follows_the_weekly_pattern(self):
        rng = np.random.default_rng(0)
        index = pd.date_range("2026-01-05", periods=5 * 168 + 72, freq="h")
        pattern = np.where(index.dayofweek < 5, 20000.0, 16000.0) + 2000 * np.sin(2 * np.pi * index.hour / 24)
        demand = pd.Series(pattern + rng.normal(0, 50, len(index)), index=index)
        spec = SarimaSpec(order=(1, 0, 0), seasonal_order=(0, 0, 0, 0), weekly_difference=True)

        _, forecast = fit_forecast(demand.iloc[:-72], spec)

        self.assertTrue(forecast.index.equals(index[-72:]))
        self.assertLess(np.abs(forecast["forecast"] - pattern[-72:]).mean(), 150)
        self.assertTrue((forecast["lower"] < forecast["upper"]).all())


if __name__ == "__main__":
    unittest.main()
