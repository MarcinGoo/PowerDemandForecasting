import unittest

import numpy as np

from src.hyperparameter_tuning import HORIZON, MIN_TRAIN_HOURS, tuning_cutoffs


class TestTuningWindows(unittest.TestCase):
    def test_tuning_windows_do_not_overlap_evaluation_or_final_test(self):
        n_hours = 8775
        evaluation = np.linspace(MIN_TRAIN_HOURS, n_hours - 2 * HORIZON, num=12, dtype=int)
        tuning = tuning_cutoffs(n_hours)
        self.assertEqual(len(tuning), 11)
        self.assertGreaterEqual(np.abs(tuning[:, None] - evaluation[None, :]).min(), HORIZON)
        self.assertLessEqual(tuning.max() + HORIZON, n_hours - HORIZON)


if __name__ == "__main__":
    unittest.main()
