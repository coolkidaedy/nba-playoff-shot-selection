import unittest

import pandas as pd

from scripts.validation import scores, splits


class ValidationTests(unittest.TestCase):
    def test_errors_in_percentage_points(self):
        frame = pd.DataFrame(
            dict(sample=["a", "a"], model=["b", "b"], actual=[0.4, 0.6], prediction=[0.5, 0.5])
        )
        result = scores(frame, ["sample", "model"]).iloc[0]
        self.assertAlmostEqual(result.mae_pp, 10)
        self.assertAlmostEqual(result.rmse_pp, 10)
        self.assertAlmostEqual(result.r2, 0)

    def test_holdout_in_fold_is_rejected(self):
        meta = pd.DataFrame(dict(split=["development", "test"], season_start=[2022, 2023]))
        folds = pd.DataFrame(dict(fold=[2023, 2023], row_id=[0, 1], role=["train", "validation"]))
        with self.assertRaisesRegex(ValueError, "Invalid temporal split"):
            list(splits(meta, folds))
