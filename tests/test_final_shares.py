import unittest
import pandas as pd

from scripts.evaluate import partition


class PartitionTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(train=[2022], test=[2023])
        self.meta = pd.DataFrame(
            dict(
                split=["development", "test"],
                season_start=[2022, 2023],
                series_id=[1, 2],
                game_date=[1, 4],
                next_game_date=[2, 5],
            )
        )

    def test_partition(self):
        a, b = partition(self.meta, self.plan)
        self.assertEqual((list(a), list(b)), ([0], [1]))

    def test_series_leakage(self):
        self.meta.loc[1, "series_id"] = 1
        with self.assertRaises(ValueError):
            partition(self.meta, self.plan)

    def test_date_overlap(self):
        self.meta.loc[0, "next_game_date"] = 4
        with self.assertRaises(ValueError):
            partition(self.meta, self.plan)
