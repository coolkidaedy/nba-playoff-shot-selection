from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.audit_playoffs import (
    ROOT,
    REGION_NAMES,
    build_next_game_observations,
    build_team_games,
    download_seasons,
    fetch_bytes,
    normalize_shots,
    season_label,
    sha256,
)


METRICS = ["fga", "fgm", "fg3a", "fg3m"]
NBA_BOX_COLUMNS = {
    "field_goals_attempted": "fga",
    "field_goals_made": "fgm",
    "three_pointers_attempted": "fg3a",
    "three_pointers_made": "fg3m",
}
ESPN_BOX_COLUMNS = {
    "field_goals_attempted": "fga",
    "field_goals_made": "fgm",
    "three_point_field_goals_attempted": "fg3a",
    "three_point_field_goals_made": "fg3m",
}
RELEASES = {
    "espn_boxes": ("espn", "espn_nba_team_boxscores", "team_box"),
    "espn_schedule": ("espn", "espn_nba_schedules", "nba_schedule"),
    "nba_boxes": ("nba_boxes", "nba_stats_team_boxscores", "team_boxscores"),
}


def download_reference_data(years: list[int], raw_dir: Path, offline: bool) -> list[dict]:
    tasks = []
    for kind, (directory, tag, stem) in RELEASES.items():
        folder = raw_dir / directory
        folder.mkdir(parents=True, exist_ok=True)
        metadata_path = folder / ("release.json" if kind == "nba_boxes" else f"{tag}_release.json")
        api_url = (
            f"https://api.github.com/repos/sportsdataverse/sportsdataverse-data/releases/tags/{tag}"
        )
        if not metadata_path.exists():
            if offline:
                raise ValueError(f"Missing cached reference metadata: {metadata_path}")
            metadata_path.write_bytes(fetch_bytes(api_url))
        release = json.loads(metadata_path.read_text())
        assets = {a["name"]: a for a in release["assets"]}
        for year in years:
            asset = assets[f"{stem}_{year + 1}.parquet"]
            digest = asset.get("digest", "")
            if not digest or not digest.startswith("sha256:"):
                raise ValueError(f"No SHA-256 published for {asset['name']}")
            tasks.append((kind, year, folder / asset["name"], asset, api_url))

    def download(task):
        kind, year, path, asset, api_url = task
        expected = asset["digest"].split(":", 1)[1]
        if not path.exists() or sha256(path) != expected:
            if offline:
                raise ValueError(f"Missing or checksum-mismatched reference file: {path}")
            content = fetch_bytes(asset["browser_download_url"])
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"Reference checksum mismatch: {path.name}")
            temporary = path.with_suffix(".parquet.part")
            temporary.write_bytes(content)
            temporary.replace(path)
        return {
            "kind": kind,
            "season_start": year,
            "asset_id": asset["id"],
            "url": asset["browser_download_url"],
            "sha256": expected,
            "asset_updated_at": asset["updated_at"],
            "release_metadata_url": api_url,
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(download, tasks))


def load_nba_boxes(years: list[int], raw_dir: Path) -> pd.DataFrame:
    frames = []
    for year in years:
        box = pd.read_parquet(raw_dir / "nba_boxes" / f"team_boxscores_{year + 1}.parquet")
        box = box.rename(columns=NBA_BOX_COLUMNS)
        if not box["season"].eq(year + 1).all():
            raise ValueError("Unexpected NBA box-score season")
        box["season_start"] = year
        box["game_id"] = box["game_id"].astype(str).str.zfill(10)
        box["team_id"] = box["team_id"].astype("int64")
        frames.append(box[["season_start", "game_id", "team_id", "side", "points"] + METRICS])
    boxes = pd.concat(frames, ignore_index=True)
    if boxes.duplicated(["game_id", "team_id"]).any():
        raise ValueError("Duplicate NBA box scores")
    if not boxes.groupby("game_id").size().eq(2).all():
        raise ValueError("Expected two NBA box scores per game")
    if boxes[METRICS + ["points"]].isna().any().any():
        raise ValueError("Missing NBA box-score totals")
    if not boxes["side"].isin(["home", "away"]).all():
        raise ValueError("Unknown NBA home/away designation")
    return boxes


def aggregate_shots(shots: pd.DataFrame) -> pd.DataFrame:
    return (
        shots.groupby(["season_start", "GAME_ID", "TEAM_ID"], as_index=False)
        .agg(
            game_date=("game_date", "first"),
            team_name=("TEAM_NAME", "first"),
            fga=("SHOT_MADE_FLAG", "size"),
            fgm=("SHOT_MADE_FLAG", "sum"),
            fg3a=("three_attempted", "sum"),
            fg3m=("three_made", "sum"),
        )
        .rename(columns={"GAME_ID": "game_id", "TEAM_ID": "team_id"})
    )


def reconcile_shots(shots: pd.DataFrame, boxes: pd.DataFrame) -> pd.DataFrame:
    actual = aggregate_shots(shots)
    reference = boxes[["season_start", "game_id", "team_id"] + METRICS]
    result = actual.merge(
        reference,
        on=["season_start", "game_id", "team_id"],
        how="outer",
        suffixes=("_shots", "_nba"),
        indicator="coverage",
        validate="one_to_one",
    )
    result["shooting_matches_nba"] = result["coverage"].eq("both")
    for metric in METRICS:
        result[f"delta_{metric}_shots_minus_nba"] = (
            result[f"{metric}_shots"] - result[f"{metric}_nba"]
        )
        result["shooting_matches_nba"] &= result[f"{metric}_shots"].eq(result[f"{metric}_nba"])
    return result


def nba_inventory(shots: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for game_id, group in shots.groupby("GAME_ID", sort=True):
        teams = sorted(group["TEAM_ID"].unique())
        if len(teams) != 2 or group["game_date"].nunique() != 1:
            raise ValueError(f"Invalid game inventory row: {game_id}")
        rows.append(
            {
                "game_id": game_id,
                "season_start": int(group["season_start"].iloc[0]),
                "game_date": group["game_date"].iloc[0],
                "team_low": teams[0],
                "team_high": teams[1],
            }
        )
    return pd.DataFrame(rows)


def load_espn_playoffs(
    years: list[int], raw_dir: Path, names: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    schedules, boxes, excluded = [], [], []
    for year in years:
        schedule = pd.read_parquet(raw_dir / "espn" / f"nba_schedule_{year + 1}.parquet")
        schedule = schedule[schedule["season_type"].eq(3)].copy()
        if not schedule["season"].eq(year + 1).all():
            raise ValueError("Unexpected ESPN schedule season")
        incomplete = schedule.loc[
            ~schedule["status_type_completed"].eq(True),
            ["game_id", "game_date", "status_type_name"],
        ].copy()
        incomplete["season_start"] = year
        excluded.append(incomplete)
        schedule = schedule[schedule["status_type_completed"].eq(True)].copy()
        schedule["home_nba_team_id"] = schedule["home_display_name"].map(names)
        schedule["away_nba_team_id"] = schedule["away_display_name"].map(names)
        if schedule[["home_nba_team_id", "away_nba_team_id"]].isna().any().any():
            raise ValueError("Unmapped ESPN playoff team")
        schedule["game_date"] = pd.to_datetime(schedule["game_date"])
        schedule["season_start"] = year
        schedule["team_low"] = schedule[["home_nba_team_id", "away_nba_team_id"]].min(axis=1)
        schedule["team_high"] = schedule[["home_nba_team_id", "away_nba_team_id"]].max(axis=1)
        schedule = schedule.rename(
            columns={"game_id": "espn_game_id", "neutral_site": "espn_neutral_site"}
        )
        schedules.append(
            schedule[
                [
                    "season_start",
                    "espn_game_id",
                    "game_date",
                    "team_low",
                    "team_high",
                    "home_nba_team_id",
                    "away_nba_team_id",
                    "home_score",
                    "away_score",
                    "espn_neutral_site",
                    "venue_full_name",
                    "venue_address_city",
                ]
            ]
        )
        box = pd.read_parquet(raw_dir / "espn" / f"team_box_{year + 1}.parquet")
        box = box[box["season_type"].eq(3)].rename(columns=ESPN_BOX_COLUMNS).copy()
        box["team_id"] = box["team_display_name"].map(names)
        if box["team_id"].isna().any():
            raise ValueError("Unmapped ESPN playoff box-score team")
        boxes.append(
            box.rename(columns={"game_id": "espn_game_id"})[
                ["espn_game_id", "team_id", "team_score", "team_home_away"] + METRICS
            ]
        )
    schedule = pd.concat(schedules, ignore_index=True)
    box = pd.concat(boxes, ignore_index=True)
    if (
        schedule["espn_game_id"].duplicated().any()
        or box.duplicated(["espn_game_id", "team_id"]).any()
    ):
        raise ValueError("Duplicate ESPN reference rows")
    return schedule, box, pd.concat(excluded, ignore_index=True)


def verify_playoffs(shots, nba_boxes, espn_schedule, espn_boxes, report_dir):
    inventory = nba_inventory(shots)
    keys = ["season_start", "game_date", "team_low", "team_high"]
    games = inventory.merge(
        espn_schedule, on=keys, how="outer", indicator="schedule_coverage", validate="one_to_one"
    )
    games.to_csv(report_dir / "playoff_schedule_reconciliation.csv", index=False)
    if not games["schedule_coverage"].eq("both").all():
        raise ValueError(
            "Playoff schedule differs from ESPN; see playoff_schedule_reconciliation.csv"
        )
    crosswalk = games[["game_id", "espn_game_id"]]
    reconciliation = reconcile_shots(shots, nba_boxes)
    espn = espn_boxes.merge(crosswalk, on="espn_game_id", how="outer", validate="many_to_one")
    ref = espn[
        ["game_id", "team_id", "espn_game_id", "team_score", "team_home_away"] + METRICS
    ].rename(columns={m: f"{m}_espn" for m in METRICS})
    reconciliation = reconciliation.merge(
        ref,
        on=["game_id", "team_id"],
        how="outer",
        validate="one_to_one",
        indicator="espn_box_coverage",
    )
    reconciliation["nba_matches_espn"] = reconciliation["espn_box_coverage"].eq("both")
    for metric in METRICS:
        reconciliation[f"delta_{metric}_shots_minus_espn"] = (
            reconciliation[f"{metric}_shots"] - reconciliation[f"{metric}_espn"]
        )
        reconciliation["nba_matches_espn"] &= reconciliation[f"{metric}_nba"].eq(
            reconciliation[f"{metric}_espn"]
        )
    source_context = nba_boxes[["game_id", "team_id", "points", "side"]]
    reconciliation = reconciliation.merge(
        source_context, on=["game_id", "team_id"], how="outer", validate="one_to_one"
    )
    reconciliation["box_context_matches"] = reconciliation["points"].eq(
        reconciliation["team_score"]
    ) & reconciliation["side"].eq(reconciliation["team_home_away"])
    for side in ("home", "away"):
        compare = games[["game_id", f"{side}_nba_team_id", f"{side}_score"]].rename(
            columns={f"{side}_nba_team_id": "team_id", f"{side}_score": "schedule_score"}
        )
        rows = reconciliation["side"].eq(side)
        joined = reconciliation.loc[rows, ["game_id", "team_id", "points"]].merge(
            compare, on=["game_id", "team_id"], how="left", validate="one_to_one"
        )
        if not joined["points"].eq(joined["schedule_score"]).all():
            raise ValueError("NBA points/home designation disagrees with ESPN schedule")
    reconciliation["team_fully_verified"] = (
        reconciliation["shooting_matches_nba"]
        & reconciliation["nba_matches_espn"]
        & reconciliation["box_context_matches"]
    )
    reconciliation["disagreement_type"] = np.select(
        [
            ~reconciliation["box_context_matches"],
            ~reconciliation["shooting_matches_nba"] & reconciliation["nba_matches_espn"],
            reconciliation["shooting_matches_nba"] & ~reconciliation["nba_matches_espn"],
            ~reconciliation["shooting_matches_nba"] & ~reconciliation["nba_matches_espn"],
        ],
        [
            "score_or_home_designation",
            "shot_archive_vs_agreeing_boxes",
            "espn_vs_agreeing_nba_and_shots",
            "multiple_source_disagreement",
        ],
        default="none",
    )
    game_checks = reconciliation.groupby("game_id").agg(
        verified_team_rows=("team_fully_verified", "sum"), reference_team_rows=("team_id", "size")
    )
    games = games.merge(game_checks, on="game_id", validate="one_to_one")
    games["shooting_verified"] = games["verified_team_rows"].eq(2) & games[
        "reference_team_rows"
    ].eq(2)
    reconciliation.to_csv(report_dir / "playoff_shooting_reconciliation.csv", index=False)
    reconciliation.loc[~reconciliation["team_fully_verified"]].to_csv(
        report_dir / "playoff_shooting_discrepancies.csv", index=False
    )
    games.to_csv(report_dir / "playoff_schedule_reconciliation.csv", index=False)
    return games, reconciliation


def build_regular_baselines(shots: pd.DataFrame, boxes: pd.DataFrame):
    reconciliation = reconcile_shots(shots, boxes)
    if not reconciliation["coverage"].eq("both").all():
        raise ValueError("Regular-season NBA shot/box inventories differ")
    dates = shots.groupby("GAME_ID")["game_date"].first()
    box = boxes.copy()
    box["game_date"] = box["game_id"].map(dates)
    other = box[["game_id", "team_id", "points"]].rename(
        columns={"team_id": "opponent_id", "points": "opponent_points"}
    )
    paired = box.merge(other, on="game_id", validate="many_to_many")
    paired = paired[paired["team_id"].ne(paired["opponent_id"])].copy()
    paired["won"] = paired["points"].gt(paired["opponent_points"]).astype(int)
    agg = {m: (m, "sum") for m in METRICS}
    offense = paired.groupby(["season_start", "team_id"], as_index=False).agg(
        **agg,
        games=("game_id", "nunique"),
        wins=("won", "sum"),
        last_regular_game_date=("game_date", "max"),
    )
    defense = (
        paired.groupby(["season_start", "opponent_id"], as_index=False)
        .agg(**agg)
        .rename(columns={"opponent_id": "team_id", **{m: f"allowed_{m}" for m in METRICS}})
    )
    baselines = offense.merge(defense, on=["season_start", "team_id"], validate="one_to_one")
    baselines["offensive_efg"] = (baselines["fgm"] + 0.5 * baselines["fg3m"]) / baselines["fga"]
    baselines["defensive_efg"] = (
        baselines["allowed_fgm"] + 0.5 * baselines["allowed_fg3m"]
    ) / baselines["allowed_fga"]
    baselines["win_pct"] = baselines["wins"] / baselines["games"]
    complete_games = reconciliation.groupby("game_id")["shooting_matches_nba"].all()
    complete_games = set(complete_games[complete_games].index)
    verified = shots[shots["GAME_ID"].isin(complete_games)]
    shot_counts = pd.crosstab(
        [verified["season_start"], verified["TEAM_ID"]], verified["region"]
    ).reindex(columns=REGION_NAMES, fill_value=0)
    shot_counts.index.names = ["season_start", "team_id"]
    counts = shot_counts.reset_index()
    profile_games = (
        verified.groupby(["season_start", "TEAM_ID"])["GAME_ID"]
        .nunique()
        .rename("profile_games")
        .reset_index()
        .rename(columns={"TEAM_ID": "team_id"})
    )
    counts = counts.merge(profile_games, on=["season_start", "team_id"], validate="one_to_one")
    counts["profile_fga"] = counts[REGION_NAMES].sum(axis=1)
    for region in REGION_NAMES:
        counts[f"offensive_{region}_share"] = counts[region] / counts["profile_fga"]
    pairs = paired[["season_start", "game_id", "team_id", "opponent_id"]]
    located = verified[["season_start", "GAME_ID", "TEAM_ID", "region"]].rename(
        columns={"GAME_ID": "game_id", "TEAM_ID": "team_id"}
    )
    located = located.merge(
        pairs, on=["season_start", "game_id", "team_id"], validate="many_to_one"
    )
    allowed = pd.crosstab(
        [located["season_start"], located["opponent_id"]], located["region"]
    ).reindex(columns=REGION_NAMES, fill_value=0)
    allowed.index.names = ["season_start", "team_id"]
    allowed["allowed_profile_fga"] = allowed[REGION_NAMES].sum(axis=1)
    for region in REGION_NAMES:
        allowed[f"defensive_{region}_share"] = allowed[region] / allowed["allowed_profile_fga"]
    profile_columns = ["season_start", "team_id", "profile_games", "profile_fga"] + [
        f"offensive_{r}_share" for r in REGION_NAMES
    ]
    baselines = baselines.merge(
        counts[profile_columns], on=["season_start", "team_id"], validate="one_to_one"
    )
    baselines = baselines.merge(
        allowed.drop(columns=REGION_NAMES).reset_index(),
        on=["season_start", "team_id"],
        validate="one_to_one",
    )
    baselines["profile_game_fraction"] = baselines["profile_games"] / baselines["games"]
    names = (
        shots[["TEAM_ID", "TEAM_NAME"]]
        .drop_duplicates()
        .rename(columns={"TEAM_ID": "team_id", "TEAM_NAME": "team_name"})
    )
    baselines = baselines.merge(names, on="team_id", validate="many_to_one")
    return baselines, reconciliation


def add_context(team_games, game_reference, nba_boxes):
    context = team_games.merge(
        game_reference[
            [
                "game_id",
                "espn_game_id",
                "home_nba_team_id",
                "espn_neutral_site",
                "shooting_verified",
            ]
        ],
        on="game_id",
        validate="many_to_one",
    )
    context["bubble_playoffs"] = context["season_start"].eq(2019)
    context["current_neutral_site"] = context["espn_neutral_site"] | context["bubble_playoffs"]
    context["current_defending_nominal_home"] = context["defending_team_id"].eq(
        context["home_nba_team_id"]
    )
    context["current_defending_home_court"] = (
        context["current_defending_nominal_home"] & ~context["current_neutral_site"]
    )
    own = nba_boxes[["game_id", "team_id", "points"]].rename(
        columns={"team_id": "defending_team_id", "points": "defending_points"}
    )
    opp = nba_boxes[["game_id", "team_id"] + METRICS].rename(
        columns={"team_id": "opponent_id", **{m: f"official_opponent_{m}" for m in METRICS}}
    )
    opp_points = nba_boxes[["game_id", "team_id", "points"]].rename(
        columns={"team_id": "opponent_id", "points": "opponent_points"}
    )
    context = context.merge(own, on=["game_id", "defending_team_id"], validate="one_to_one")
    context = context.merge(opp, on=["game_id", "opponent_id"], validate="one_to_one")
    context = context.merge(opp_points, on=["game_id", "opponent_id"], validate="one_to_one")
    context = context.sort_values(["series_id", "defending_team_id", "game_number"]).reset_index(
        drop=True
    )
    context["defending_won_current_game"] = (
        context["defending_points"].gt(context["opponent_points"]).astype(int)
    )
    grouping = ["series_id", "defending_team_id"]
    group = context.groupby(grouping, sort=False)
    context["series_wins"] = group["defending_won_current_game"].cumsum()
    context["series_losses"] = context["game_number"] - context["series_wins"]
    if not (group.cumcount() + 1).eq(context["game_number"]).all():
        raise ValueError("Incomplete playoff prefix prevents reliable standings")
    context["series_margin"] = context["series_wins"] - context["series_losses"]
    context["defending_facing_elimination"] = context["series_losses"].eq(3)
    context["opponent_facing_elimination"] = context["series_wins"].eq(3)
    cumulative = group[
        ["official_opponent_fga", "official_opponent_fgm", "official_opponent_fg3m"]
    ].cumsum()
    context["series_to_date_opponent_efg"] = (
        cumulative["official_opponent_fgm"] + 0.5 * cumulative["official_opponent_fg3m"]
    ) / cumulative["official_opponent_fga"]
    return context


def enrich_observations(team_games: pd.DataFrame, baselines: pd.DataFrame):
    observations = build_next_game_observations(team_games)
    identity = ["season_start", "series_id", "defending_team_id", "opponent_id", "game_number"]
    safe_next = [
        "game_id",
        "espn_game_id",
        "current_neutral_site",
        "current_defending_nominal_home",
        "current_defending_home_court",
        "shooting_verified",
    ]
    following = team_games[identity + safe_next].copy()
    following["game_number"] -= 1
    following = following.rename(
        columns={
            "game_id": "next_game_id",
            "espn_game_id": "next_espn_game_id",
            "current_neutral_site": "next_neutral_site",
            "current_defending_nominal_home": "next_defending_nominal_home",
            "current_defending_home_court": "next_defending_home_court",
            "shooting_verified": "next_shooting_verified",
        }
    )
    observations = observations.merge(
        following, on=identity + ["next_game_id"], validate="one_to_one"
    )
    previous = team_games[identity + ["shooting_verified"]].copy()
    previous["game_number"] += 1
    previous = previous.rename(columns={"shooting_verified": "previous_shooting_verified"})
    observations = observations.merge(previous, on=identity, how="left", validate="one_to_one")
    observations["previous_shooting_verified"] = (
        observations["previous_shooting_verified"].fillna(False).astype(bool)
    )
    observations["next_game_number"] = observations["game_number"] + 1
    observations["rest_days_before_next_game"] = (
        observations["next_game_date"] - observations["game_date"]
    ).dt.days - 1
    if observations["rest_days_before_next_game"].lt(0).any():
        raise ValueError("Negative rest days")
    for role, id_column in [("opponent", "opponent_id"), ("defending", "defending_team_id")]:
        reference = baselines.rename(
            columns={
                "team_id": id_column,
                **{
                    c: f"rs_{role}_{c}"
                    for c in baselines.columns
                    if c not in ["season_start", "team_id"]
                },
            }
        )
        observations = observations.merge(
            reference, on=["season_start", id_column], how="left", validate="many_to_one"
        )
        last_date = observations[f"rs_{role}_last_regular_game_date"]
        if not last_date.lt(observations["game_date"]).all():
            raise ValueError(f"Missing or post-cutoff regular-season baseline for {role}")
    observations["eligible_level_model"] = (
        observations["shooting_verified"] & observations["next_shooting_verified"]
    )
    observations["eligible_change_model"] = (
        observations["eligible_level_model"]
        & observations["has_previous_game"]
        & observations["previous_shooting_verified"]
    )
    return observations


def feature_catalog(observations: pd.DataFrame) -> dict:
    context = [
        "game_number",
        "next_game_number",
        "round",
        "series_wins",
        "series_losses",
        "series_margin",
        "defending_won_current_game",
        "defending_facing_elimination",
        "opponent_facing_elimination",
        "current_defending_nominal_home",
        "current_defending_home_court",
        "current_neutral_site",
        "next_defending_nominal_home",
        "next_defending_home_court",
        "next_neutral_site",
        "bubble_playoffs",
        "rest_days_before_next_game",
    ]
    baseline = [
        "opponent_efg",
        "series_to_date_opponent_efg",
        "rs_opponent_offensive_efg",
        "rs_defending_defensive_efg",
        "rs_opponent_win_pct",
        "rs_defending_win_pct",
    ] + context
    profiles = [f"opponent_{r}_share" for r in REGION_NAMES]
    regular_profiles = [f"rs_opponent_offensive_{r}_share" for r in REGION_NAMES] + [
        f"rs_defending_defensive_{r}_share" for r in REGION_NAMES
    ]
    changes = ["change_opponent_efg"] + [f"change_opponent_{r}_share" for r in REGION_NAMES]
    groups = {
        "baseline": baseline,
        "current_shot_profiles": profiles,
        "regular_season_shot_profiles": regular_profiles,
        "game_to_game_changes": changes,
    }
    allowed = set(sum(groups.values(), []))
    if allowed - set(observations.columns):
        raise ValueError("Feature allowlist contains absent columns")
    if any(c.startswith("target_") for c in allowed):
        raise ValueError("Target leakage in feature allowlist")
    return {
        "prediction_cutoff": "Immediately before game t+1; performance statistics use games through t only.",
        "groups": groups,
        "primary_target": "target_next_opponent_efg",
        "secondary_target": "target_efg_improvement",
        "metadata_and_quality_only": sorted(
            set(observations.columns)
            - allowed
            - {"target_next_opponent_efg", "target_efg_improvement"}
        ),
        "notes": [
            "Use these explicit feature lists instead of selecting all numeric columns.",
            "Rest and venue use the retrospective final schedule, not a historical schedule snapshot as of the end of game t.",
            "Official series-to-date eFG and standings include all completed games through t, even if their shot-location records fail reconciliation.",
            "Regional regular-season baselines use only games with matching FGA/FGM/3PA/3PM for both teams; full-season efficiency uses all official regular-season boxes.",
            "Regular-season profile coverage and data-quality flags are metadata, not model predictors.",
            "Use game_to_game_changes only on eligible_change_model rows. Compare against level-only models on those same rows.",
            "All share groups sum to one; select a reference category for unregularized linear regression.",
        ],
    }


def run(args):
    years = list(range(args.start_season, args.end_season + 1))
    if not years:
        raise ValueError("Invalid season range")
    args.report_dir.mkdir(parents=True, exist_ok=True)
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    sources = download_seasons(years, args.raw_dir, args.offline, "po")
    sources += download_seasons(years, args.raw_dir, args.offline, "rg")
    sources += download_reference_data(years, args.raw_dir, args.offline)
    nba_boxes = load_nba_boxes(years, args.raw_dir)
    playoff_frames, regular_frames = [], []
    for year in years:
        playoff_frames.append(
            normalize_shots(pd.read_parquet(args.raw_dir / f"po_{year}.parquet"), year)[0]
        )
        regular_frames.append(
            normalize_shots(pd.read_parquet(args.raw_dir / f"{year}.parquet"), year, "rg")[0]
        )
    playoffs = pd.concat(playoff_frames, ignore_index=True)
    regular = pd.concat(regular_frames, ignore_index=True)
    names_frame = regular[["TEAM_NAME", "TEAM_ID"]].drop_duplicates()
    if names_frame["TEAM_NAME"].duplicated().any():
        raise ValueError("Ambiguous NBA team name mapping")
    names = dict(zip(names_frame["TEAM_NAME"], names_frame["TEAM_ID"]))
    po_boxes = nba_boxes[nba_boxes["game_id"].str.startswith("004")].copy()
    rg_boxes = nba_boxes[nba_boxes["game_id"].str.startswith("002")].copy()
    espn_schedule, espn_boxes, postponed = load_espn_playoffs(years, args.raw_dir, names)
    postponed.to_csv(args.report_dir / "espn_noncompleted_playoff_entries.csv", index=False)
    game_reference, shooting = verify_playoffs(
        playoffs, po_boxes, espn_schedule, espn_boxes, args.report_dir
    )
    if not shooting["box_context_matches"].all():
        raise ValueError("NBA and ESPN scores/home designations disagree; inspect reconciliation")
    print(
        f"Playoff inventory: {len(game_reference)} games matched to ESPN; shooting discrepancies in "
        f"{int((~game_reference.shooting_verified).sum())} games.",
        flush=True,
    )
    baselines, rg_audit = build_regular_baselines(regular, rg_boxes)
    rg_audit.to_csv(args.report_dir / "regular_season_shooting_reconciliation.csv", index=False)
    baselines.to_parquet(args.processed_dir / "regular_season_baselines.parquet", index=False)
    tg, structural_games, _ = build_team_games(playoffs)
    if not structural_games["usable"].all():
        raise ValueError(
            "Structural playoff exclusions require manual review before constructing standings"
        )
    tg = add_context(tg, game_reference, po_boxes)
    observations = enrich_observations(tg, baselines)
    catalog = feature_catalog(observations)
    required_model = (
        catalog["groups"]["baseline"]
        + catalog["groups"]["current_shot_profiles"]
        + catalog["groups"]["regular_season_shot_profiles"]
    )
    if observations[required_model].isna().any().any():
        raise ValueError("Unexpected missing baseline/context/profile features")
    tg.to_parquet(args.processed_dir / "playoff_team_games_with_context.parquet", index=False)
    observations.to_parquet(
        args.processed_dir / "next_game_observations_enriched.parquet", index=False
    )
    model = observations[observations["eligible_level_model"]].copy()
    change_model = observations[observations["eligible_change_model"]].copy()
    model.to_parquet(args.processed_dir / "model_observations.parquet", index=False)
    change_model.to_parquet(args.processed_dir / "model_change_observations.parquet", index=False)
    (args.report_dir / "feature_catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    summary_rows = []
    for year in years:
        games = game_reference[game_reference["season_start"].eq(year)]
        obs = observations[observations["season_start"].eq(year)]
        rs = baselines[baselines["season_start"].eq(year)]
        rga = rg_audit[rg_audit["season_start"].eq(year)]
        summary_rows.append(
            {
                "season": season_label(year),
                "season_start": year,
                "split": "development" if year <= 2022 else "test",
                "schedule_verified_games": len(games),
                "shooting_verified_games": int(games["shooting_verified"].sum()),
                "discrepant_games": int((~games["shooting_verified"]).sum()),
                "all_next_game_rows": len(obs),
                "verified_level_rows": int(obs["eligible_level_model"].sum()),
                "verified_change_rows": int(obs["eligible_change_model"].sum()),
                "regular_season_games": rga["game_id"].nunique(),
                "regular_season_profile_games": rga.loc[
                    rga["game_id"].isin(
                        rga.groupby("game_id")["shooting_matches_nba"].all().loc[lambda s: s].index
                    ),
                    "game_id",
                ].nunique(),
                "minimum_team_regular_profile_game_fraction": float(
                    rs["profile_game_fraction"].min()
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.report_dir / "verified_sample_size_by_season.csv", index=False)
    coverage = baselines[
        [
            "season_start",
            "team_id",
            "team_name",
            "games",
            "profile_games",
            "profile_game_fraction",
            "last_regular_game_date",
        ]
    ]
    coverage.to_csv(args.report_dir / "regular_season_baseline_coverage.csv", index=False)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_files": sources,
        "verification": {
            "playoff_games_matched_to_espn_schedule": len(game_reference),
            "nba_espn_box_rows": len(shooting),
            "nba_espn_totals_agree": bool(shooting["nba_matches_espn"].all()),
            "nba_espn_discrepant_team_game_rows": int((~shooting["nba_matches_espn"]).sum()),
            "nba_espn_disagreements": shooting.loc[
                ~shooting["nba_matches_espn"],
                ["game_id", "team_id", "espn_game_id"]
                + [f"{m}_{source}" for source in ["nba", "espn"] for m in METRICS],
            ].to_dict(orient="records"),
            "shot_archive_discrepant_team_game_rows": int(
                (~shooting["shooting_matches_nba"]).sum()
            ),
            "games_excluded_for_any_shooting_disagreement": int(
                (~game_reference["shooting_verified"]).sum()
            ),
            "excluded_noncompleted_espn_playoff_schedule_entries": len(postponed),
        },
        "model_rows": {
            "all": len(observations),
            "verified_levels": len(model),
            "verified_changes": len(change_model),
        },
        "split_counts": summary.groupby("split")[["verified_level_rows", "verified_change_rows"]]
        .sum()
        .to_dict(orient="index"),
        "limitations": [
            "Matching box totals does not independently verify every shot's location, shooter or timestamp.",
            "Games with any shot-total discrepancy are retained in the audit but excluded from model rows requiring that game's shot features or target.",
            "Two 2020 team-game totals disagree between ESPN and official NBA boxes; the shot archive agrees with NBA in those two rows. These games are conservatively excluded too.",
            "Regular-season shot-region profiles use a verified subset of games; exclusions may be nonrandom. Full-season eFG and win percentages use all official boxes.",
            "ESPN neutral_site is false for the 2020 bubble; the pipeline explicitly overrides it for all 2019-20 playoff games.",
            "Next-game venue and rest use retrospective final schedules. Cutoff is immediately before t+1, not necessarily immediately after t.",
            "Reference data was retrieved retrospectively and may include historical statistical corrections.",
            "Rows within a series are dependent; no models or preprocessing have been fitted.",
        ],
        "seasons": summary.to_dict(orient="records"),
    }
    (args.report_dir / "verification_and_features_summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        summary[
            [
                "season",
                "schedule_verified_games",
                "shooting_verified_games",
                "verified_level_rows",
                "verified_change_rows",
            ]
        ].to_string(index=False)
    )
    print("\nModel split counts:", report["split_counts"])


def main():
    parser = argparse.ArgumentParser(
        description="Reconcile playoff data and build pre-next-game baselines/context.\n\nRun from the project root with:\n    .venv/bin/python -m scripts.prepare_features [--offline]\n\nThe original audit outputs are preserved. Enriched and verified modeling tables\nare written separately, with explicit feature allowlists and quality flags."
    )
    parser.add_argument("--start-season", type=int, default=2015)
    parser.add_argument("--end-season", type=int, default=2024)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--offline", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
