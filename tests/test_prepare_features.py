import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from scripts.audit_playoffs import build_team_games, normalize_shots
from scripts.prepare_features import (
    METRICS,
    add_context,
    aggregate_shots,
    build_regular_baselines,
    enrich_observations,
    feature_catalog,
    reconcile_shots,
)
from tests.test_audit_playoffs import fixture


def reference_boxes(shots):
    box = aggregate_shots(shots).drop(columns=["game_date", "team_name"])
    box["side"] = box["team_id"].map({1: "home", 2: "away"})
    box["points"] = box["team_id"].map({1: 100, 2: 90})
    return box


def regular_sample():
    raw = fixture((1, 2))
    raw["GAME_ID"] -= 20000000
    raw["GAME_DATE"] -= 300
    raw["_season_type"] = "rg"
    return normalize_shots(raw, 2015, "rg")[0]


def playoff_sample():
    shots, _ = normalize_shots(fixture(), 2015)
    tg, _, _ = build_team_games(shots)
    reference = tg[["game_id"]].drop_duplicates().copy()
    reference["espn_game_id"] = range(10, 10 + len(reference))
    reference["home_nba_team_id"] = 1
    reference["espn_neutral_site"] = False
    reference["shooting_verified"] = True
    return tg, reference, reference_boxes(shots)


class PreparationTests(unittest.TestCase):
    def test_outer_reconciliation_detects_missing_team_and_totals(self):
        shots, _ = normalize_shots(fixture(), 2015)
        box = reference_boxes(shots)
        box.loc[0, "fga"] += 1
        result = reconcile_shots(shots, box)
        self.assertEqual(int((~result.shooting_matches_nba).sum()), 1)
        self.assertEqual(result.loc[0, "delta_fga_shots_minus_nba"], -1)
        result = reconcile_shots(shots, box.iloc[1:])
        self.assertEqual(int(result.coverage.eq("left_only").sum()), 1)

    def test_full_season_efficiency_and_verified_subset_profile(self):
        shots = regular_sample()
        box = reference_boxes(shots)
        box.loc[box.team_id.eq(2) & box.game_id.eq("0021500102"), "fga"] += 1
        baselines, audit = build_regular_baselines(shots, box)
        offense_two = baselines[baselines.team_id.eq(2)].iloc[0]
        defense_one = baselines[baselines.team_id.eq(1)].iloc[0]
        self.assertAlmostEqual(offense_two.offensive_efg, 5 / 9)
        self.assertAlmostEqual(defense_one.defensive_efg, 5 / 9)
        self.assertEqual(offense_two.games, 2)
        self.assertTrue(baselines.profile_games.eq(1).all())
        self.assertTrue(baselines.profile_game_fraction.eq(0.5).all())
        self.assertEqual(int((~audit.shooting_matches_nba).sum()), 1)
        self.assertEqual(offense_two.offensive_backcourt_share, 0.25)
        self.assertEqual(defense_one.defensive_backcourt_share, 0.25)

    def test_standings_use_current_and_past_games(self):
        tg, reference, box = playoff_sample()
        context = add_context(tg, reference, box)
        one = context[context.defending_team_id.eq(1)]
        two = context[context.defending_team_id.eq(2)]
        self.assertEqual(one.series_wins.tolist(), [1, 2, 3, 4])
        self.assertEqual(two.series_losses.tolist(), [1, 2, 3, 4])
        self.assertTrue(one.current_defending_home_court.all())
        self.assertFalse(two.current_defending_home_court.any())
        self.assertTrue(one.opponent_facing_elimination.iloc[2])
        self.assertTrue(two.defending_facing_elimination.iloc[2])
        self.assertTrue(one.series_to_date_opponent_efg.eq(0.625).all())

    def test_bubble_has_nominal_home_but_no_home_court(self):
        tg, reference, box = playoff_sample()
        tg["season_start"] = 2019
        context = add_context(tg, reference, box)
        self.assertTrue(context.current_neutral_site.all())
        self.assertFalse(context.current_defending_home_court.any())
        self.assertTrue(
            context[context.defending_team_id.eq(1)].current_defending_nominal_home.all()
        )

    def test_bad_previous_game_cannot_enter_change_sample(self):
        tg, reference, box = playoff_sample()
        reference.loc[reference.game_id.eq("0041500102"), "shooting_verified"] = False
        rs = regular_sample()
        baselines, _ = build_regular_baselines(rs, reference_boxes(rs))
        obs = enrich_observations(add_context(tg, reference, box), baselines)
        self.assertEqual(int(obs.eligible_level_model.sum()), 2)
        self.assertTrue(obs.loc[obs.eligible_level_model, "game_number"].eq(3).all())
        self.assertFalse(obs.eligible_change_model.any())
        self.assertTrue(obs.rest_days_before_next_game.eq(0).all())

    def test_future_results_change_target_without_changing_predictors(self):
        tg, reference, box = playoff_sample()
        rs = regular_sample()
        baselines, _ = build_regular_baselines(rs, reference_boxes(rs))
        first = enrich_observations(add_context(tg, reference, box), baselines)
        changed_tg, changed_box = tg.copy(), box.copy()
        changed_tg.loc[changed_tg.game_number.eq(4), "opponent_efg"] += 0.1
        last = changed_box.game_id.eq("0041500104")
        changed_box.loc[last, "points"] = changed_box.loc[last, "team_id"].map({1: 80, 2: 110})
        changed_box.loc[last, METRICS] *= 2
        second = enrich_observations(add_context(changed_tg, reference, changed_box), baselines)
        catalog = feature_catalog(first)
        columns = sum(catalog["groups"].values(), [])
        assert_frame_equal(first[columns], second[columns])
        self.assertFalse(first.target_next_opponent_efg.equals(second.target_next_opponent_efg))
        self.assertFalse(any(c.startswith("target_") for c in columns))

    def test_late_baseline_is_rejected(self):
        tg, reference, box = playoff_sample()
        rs = regular_sample()
        baselines, _ = build_regular_baselines(rs, reference_boxes(rs))
        baselines["last_regular_game_date"] = pd.Timestamp("2016-12-01")
        with self.assertRaisesRegex(ValueError, "post-cutoff"):
            enrich_observations(add_context(tg, reference, box), baselines)


if __name__ == "__main__":
    unittest.main()
