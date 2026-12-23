import unittest
import numpy as np
from scripts.playoff_weights import fit_weight


class WeightTests(unittest.TestCase):
    def test_interior(self):
        base = np.array([[0.8, 0.2]])
        recent = np.array([[0.2, 0.8]])
        self.assertEqual(fit_weight(base, recent, 0.7 * base + 0.3 * recent), 0.3)

    def test_endpoints_and_ties(self):
        a = np.eye(2)
        b = 1 - a
        self.assertEqual(fit_weight(a, b, a), 0)
        self.assertEqual(fit_weight(a, b, b), 1)
        self.assertEqual(fit_weight(a, a, a), 0)
