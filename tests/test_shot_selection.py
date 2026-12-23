import unittest

import numpy as np
import pandas as pd

from scripts.shot_selection import history, shares, R


class SelectionTests(unittest.TestCase):
    def test_distribution(self):
        np.testing.assert_allclose(shares([[-1, 1, 3]]), [[0, 0.25, 0.75]])
        with self.assertRaises(ValueError):
            shares([[0, 0]])

    def test_chronology(self):
        d = pd.DataFrame(
            dict(
                series_id=[1] * 5,
                defending_team_id=[1, 1, 1, 1, 2],
                game_id=[4, 3, 2, 1, 1],
                game_number=[4, 3, 2, 1, 1],
                shooting_verified=[True, True, False, True, True],
            )
        )
        for r in R:
            d["opponent_" + r + "_attempts"] = 0
        d["opponent_" + R[0] + "_attempts"] = [100, 0, 50, 3, 0]
        d["opponent_" + R[1] + "_attempts"] = [0, 1, 0, 0, 20]
        g = history(d)
        self.assertEqual(g.loc[(3, 1), "history_" + R[0]], 0.75)
        self.assertEqual(g.loc[(1, 2), "history_" + R[0]], 0)
        self.assertNotIn((2, 1), g.index)
        self.assertEqual(g.loc[(3, 1), R[1]], 1)
