import unittest

import numpy as np
import pandas as pd

from scripts.robustness import adjust, weights, metrics


class RobustnessTests(unittest.TestCase):
    def test_known_venue_effect_and_neutral(self):
        h = np.array([[0.5, 0.5, -0.5, -0.5], [-0.5, -0.5, 0.5, 0.5], [0, 0, 0, 0]])
        signal = np.array([1, -1, 1, -1])[None, :, None]
        x = np.arange(3)[:, None, None] + h[:, :, None] * [2, -2] + signal
        residual, beta = adjust(x, h)
        np.testing.assert_allclose(beta, [2, -2])
        np.testing.assert_allclose(residual, np.broadcast_to(signal, x.shape))

    def test_whole_series_and_season_counts(self):
        m = pd.DataFrame(dict(series_id=list("aabbbcc"), fold=[1] * 5 + [2] * 2))
        w = weights(m, 100, np.random.default_rng(3))
        np.testing.assert_array_equal(w[:, 0], w[:, 1])
        np.testing.assert_array_equal(w[:, 2], w[:, 4])
        self.assertTrue((w[:, 0] + w[:, 2] == 2).all())
        self.assertTrue((w[:, 5:] == 1).all())

    def test_weights_match_repeated_rows(self):
        y = np.array([0.4, 0.55, 0.62])
        p = np.array([0.46, 0.5, 0.57])
        idx = [0, 0, 2]
        np.testing.assert_allclose(
            metrics(y, p, np.array([[2, 0, 1]])), metrics(y[idx], p[idx], np.ones((1, 3)))
        )
