import unittest

import pandas as pd

from scripts.prepare_model_inputs import expanding_folds


def metadata_fixture():
    return pd.DataFrame(
        [
            {
                "row_id": f"{year}:{team}",
                "season_start": year,
                "series_id": f"series-{year}",
                "split": "development" if year <= 2022 else "test",
                "game_date": pd.Timestamp(year + 1, 4, 1),
                "next_game_date": pd.Timestamp(year + 1, 4, 3),
            }
            for year in range(2015, 2025)
            for team in (1, 2)
        ]
    ).set_index("row_id")


class ModelInputTests(unittest.TestCase):
    def test_folds_are_chronological_keep_series_together_and_omit_test(self):
        metadata = metadata_fixture()
        membership, summary = expanding_folds(metadata)
        self.assertEqual(len(summary), 5)
        for fold, subset in membership.groupby("fold"):
            joined = subset.merge(metadata, left_on="row_id", right_index=True)
            self.assertTrue(joined.split.eq("development").all())
            self.assertTrue(joined[joined.role.eq("train")].season_start.lt(fold).all())
            self.assertTrue(joined[joined.role.eq("validation")].season_start.eq(fold).all())
            self.assertTrue(joined.groupby("series_id").role.nunique().eq(1).all())
            self.assertTrue(joined.groupby("series_id").size().eq(2).all())

    def test_series_crossing_splits_is_rejected(self):
        metadata = metadata_fixture()
        metadata.loc["2022:2", "split"] = "test"
        with self.assertRaisesRegex(ValueError, "crosses development/test"):
            expanding_folds(metadata)

    def test_overlapping_training_outcome_dates_are_rejected(self):
        metadata = metadata_fixture()
        metadata.loc["2017:1", "next_game_date"] = pd.Timestamp("2019-05-01")
        with self.assertRaisesRegex(ValueError, "overlap validation"):
            expanding_folds(metadata)


if __name__ == "__main__":
    unittest.main()
