import unittest

import numpy as np
import pandas as pd

from scripts.nested_selection import choose, windows


class SelectionTests(unittest.TestCase):
    def test_pooled_and_future_exclusion(self):
        rows = [
            (2016, "ridge", "a", 1, 1),
            (2016, "ridge", "b", 0, 1),
            (2017, "ridge", "a", 0, 9),
            (2017, "ridge", "b", 2, 9),
            (2018, "ridge", "a", 100, 1),
            (2018, "ridge", "b", 0, 1),
        ]
        losses = pd.DataFrame(rows, columns=["year", "model", "setting", "error", "n"])
        result = choose(losses, 2018)
        self.assertEqual(result.loc[result.selected, "setting"].tolist(), ["a"])
        self.assertAlmostEqual(result.loc[result.selected, "inner_mae"].item(), 0.1)
        pd.testing.assert_frame_equal(result, choose(losses.iloc[:4], 2018))

    def test_grid_order_breaks_ties(self):
        rows = pd.DataFrame(
            dict(year=[2016, 2016], model=["x", "x"], setting=["z", "a"], n=[2, 2], error=[2, 2])
        )
        self.assertEqual(choose(rows, 2017).selected.tolist(), [True, False])

    def test_expansion(self):
        years = np.arange(2015, 2024)
        meta = pd.DataFrame(
            dict(
                season_start=years,
                split="development",
                series_id=years,
                game_date=years,
                next_game_date=years + 0.1,
            ),
            index=years,
        )
        folds = windows(meta)
        self.assertEqual(len(folds), 7)
        for year, t, v in folds:
            self.assertEqual(list(t), list(range(2015, year)))
            self.assertEqual(list(v), [year])
            self.assertNotIn(2023, t)
