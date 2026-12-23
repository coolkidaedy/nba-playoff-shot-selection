import unittest

import numpy as np
import pandas as pd

from scripts.unsupervised import REGIONS, hosvd, reconstruct, trajectories


class TensorTests(unittest.TestCase):
    def test_full_rank_recovers_data(self):
        x = np.random.default_rng(7).normal(size=(18, 4, 5))
        factors = hosvd(x)
        _, fitted = reconstruct(x, factors, (20, 4, 5))
        np.testing.assert_allclose(x, fitted, atol=1e-12)

    def test_missing_game_excludes_both_sides(self):
        rows = [
            dict(
                series_id=s,
                defending_team_id=t,
                season="2016-17",
                defending_team_name=str(t),
                opponent_name=str(1 - t),
                game_number=g,
                **{r: g for r in REGIONS}
            )
            for s in [1, 2]
            for t in [0, 1]
            for g in range(1, 6)
        ]
        ids, x = trajectories(pd.DataFrame(rows).drop(index=1))
        self.assertEqual(ids.series_id.tolist(), [2, 2])
        np.testing.assert_array_equal(x[0, :, 0], [1, 2, 3, 4])
