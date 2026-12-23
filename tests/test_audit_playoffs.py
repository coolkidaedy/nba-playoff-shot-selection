import unittest

import pandas as pd

from scripts.audit_playoffs import (
    build_next_game_observations,
    build_team_games,
    normalize_shots,
)


def fixture(game_numbers=(1, 2, 3, 4)):
    rows = []
    for game in game_numbers:
        for team in (1, 2):
            for period in (1, 2, 3, 4):
                rows.append(
                    {
                        "GAME_ID": int(f"004150010{game}"),
                        "GAME_EVENT_ID": team * 10 + period,
                        "GAME_DATE": 20160410 + game,
                        "TEAM_ID": team,
                        "TEAM_NAME": f"Team {team}",
                        "SHOT_ATTEMPTED_FLAG": 1,
                        "SHOT_MADE_FLAG": int(period <= team),
                        "SHOT_TYPE": "3PT Field Goal" if period == 2 else "2PT Field Goal",
                        "SHOT_ZONE_BASIC": "Backcourt" if period == 2 else "Restricted Area",
                        "PERIOD": period,
                        "_season": 2015,
                        "_season_type": "po",
                    }
                )
    return pd.DataFrame(rows)


class AuditTests(unittest.TestCase):
    def prepare(self, frame):
        shots, _ = normalize_shots(frame, 2015)
        return build_team_games(shots)

    def test_defending_team_perspective_and_shares(self):
        tg, _, _ = self.prepare(fixture())
        defense_one = tg[tg.defending_team_id.eq(1)]
        self.assertTrue(defense_one.opponent_id.eq(2).all())
        self.assertTrue(defense_one.opponent_efg.eq(0.625).all())
        self.assertTrue(defense_one.opponent_backcourt_share.eq(0.25).all())
        self.assertTrue(tg.game_id.str.len().eq(10).all())

    def test_sample_sizes_and_target_alignment(self):
        frame = fixture()
        frame.loc[frame.GAME_ID.eq(41500102) & frame.TEAM_ID.eq(2), "SHOT_MADE_FLAG"] = 0
        tg, _, _ = self.prepare(frame)
        obs = build_next_game_observations(tg)
        self.assertEqual(len(obs), 6)
        self.assertEqual(int(obs.has_previous_game.sum()), 4)
        row = obs[obs.defending_team_id.eq(1) & obs.game_number.eq(1)].iloc[0]
        self.assertEqual(row.next_game_id, "0041500102")
        self.assertEqual(row.target_next_opponent_efg, 0)
        self.assertEqual(row.target_efg_improvement, 0.625)
        self.assertFalse(row.has_previous_game)

    def test_gap_does_not_create_false_next_or_previous_game(self):
        tg, _, series = self.prepare(fixture((1, 3, 4)))
        obs = build_next_game_observations(tg)
        self.assertFalse(series.iloc[0].contiguous_from_game_1)
        self.assertEqual(len(obs), 2)
        self.assertTrue(obs.game_number.eq(3).all())
        self.assertFalse(obs.has_previous_game.any())

    def test_incomplete_game_is_excluded_without_bridging(self):
        frame = fixture()
        frame = frame[~(frame.GAME_ID.eq(41500102) & frame.TEAM_ID.eq(2) & frame.PERIOD.eq(4))]
        tg, games, series = self.prepare(frame)
        self.assertEqual(int(games.usable.sum()), 3)
        self.assertFalse(series.iloc[0].first_four_usable)
        obs = build_next_game_observations(tg)
        self.assertEqual(len(obs), 2)
        self.assertTrue(obs.game_number.eq(3).all())

    def test_exact_duplicates_removed_conflicts_rejected(self):
        frame = fixture()
        _, stats = normalize_shots(pd.concat([frame, frame.iloc[[0]]]), 2015)
        self.assertEqual(stats["exact_duplicate_shots_removed"], 1)
        conflicting = frame.iloc[[0]].copy()
        conflicting["SHOT_MADE_FLAG"] = 0
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
            normalize_shots(pd.concat([frame, conflicting]), 2015)

    def test_series_cannot_be_crossed(self):
        first = fixture((1, 2))
        second = fixture((1, 2))
        second["GAME_ID"] += 10
        tg, _, _ = self.prepare(pd.concat([first, second]))
        obs = build_next_game_observations(tg)
        self.assertEqual(len(obs), 4)
        self.assertTrue(obs.game_id.str[:-1].eq(obs.next_game_id.str[:-1]).all())


if __name__ == "__main__":
    unittest.main()
