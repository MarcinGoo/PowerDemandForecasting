import unittest

import numpy as np
import pandas as pd

from src.holiday_sensitivity import add_holiday_features
from src.robustness_checks import interval_coverage


class TestRobustness(unittest.TestCase):
    def test_coverage_falls_when_one_window_is_shifted(self):
        rng = np.random.default_rng(0)
        rows = [
            {"window": w, "hour": h, "error": e + (1000.0 if w == 12 else 0.0), "abs_error": abs(e)}
            for w in range(1, 13) for h in range(24) for e in rng.normal(0, 10, 3)
        ]
        in_sample, held_out = interval_coverage(pd.DataFrame(rows))
        self.assertGreater(in_sample, held_out)
        self.assertLess(held_out, 11 / 12 + 1e-9)

    def test_holiday_flags(self):
        idx = pd.DatetimeIndex(["2026-05-01 12:00", "2026-05-08 12:00", "2026-05-13 12:00"])
        out = add_holiday_features(pd.DataFrame({"x": [1, 2, 3]}, index=idx))
        self.assertEqual(out["is_holiday"].tolist(), [1, 0, 0])
        self.assertEqual(out["is_holiday_lag_168"].tolist(), [0, 1, 0])


if __name__ == "__main__":
    unittest.main()
