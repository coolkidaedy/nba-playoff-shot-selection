from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.request

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET = "cdechoch/nba-data-archive"
REVISION = "98578e6c71730230570980c95fb5f92c986b3b30"
REGIONS = {
    "Restricted Area": "restricted_area",
    "In The Paint (Non-RA)": "other_paint",
    "Mid-Range": "midrange",
    "Left Corner 3": "corner_three",
    "Right Corner 3": "corner_three",
    "Above the Break 3": "above_break_three",
    "Backcourt": "backcourt",
}
REGION_NAMES = list(dict.fromkeys(REGIONS.values()))
REQUIRED = [
    "GAME_ID",
    "GAME_EVENT_ID",
    "GAME_DATE",
    "TEAM_ID",
    "TEAM_NAME",
    "SHOT_ATTEMPTED_FLAG",
    "SHOT_MADE_FLAG",
    "SHOT_TYPE",
    "SHOT_ZONE_BASIC",
    "PERIOD",
    "_season",
    "_season_type",
]


def season_label(year: int) -> str:
    return f"{year}-{str(year + 1)[-2:]}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_bytes(url: str) -> bytes:
    for attempt in range(3):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "statml-playoff-audit/1.0"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    raise RuntimeError("Unreachable")


def download_seasons(
    years: list[int], raw_dir: Path, offline: bool, season_type: str = "po"
) -> list[dict]:
    if season_type not in {"po", "rg"}:
        raise ValueError("season_type must be po or rg")
    raw_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = raw_dir / "source_files.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata["revision"] != REVISION:
            raise ValueError("Cached metadata uses a different source revision")
    else:
        if offline:
            raise ValueError("No cached source metadata; run once without --offline")
        url = f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}/per_season/shotdetail?limit=1000"
        metadata = {"dataset": DATASET, "revision": REVISION, "files": json.loads(fetch_bytes(url))}
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    entries = {item["path"]: item for item in metadata["files"]}

    def download(year: int) -> dict:
        filename = f"po_{year}.parquet" if season_type == "po" else f"{year}.parquet"
        relative = f"per_season/shotdetail/{filename}"
        entry = entries[relative]
        expected = entry["lfs"]["oid"]
        path = raw_dir / filename
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{relative}"
        if not path.exists() or sha256(path) != expected:
            if offline:
                raise ValueError(f"Missing or checksum-mismatched cached file: {path}")
            content = fetch_bytes(url)
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"Source checksum mismatch: {url}")
            temporary = path.with_suffix(".parquet.part")
            temporary.write_bytes(content)
            temporary.replace(path)
        print(f"Verified {season_label(year)}: {path.name}", flush=True)
        return {
            "season": season_label(year),
            "season_start": year,
            "season_type": season_type,
            "url": url,
            "sha256": expected,
            "bytes": path.stat().st_size,
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(download, years))


def normalize_shots(
    frame: pd.DataFrame, year: int, season_type: str = "po"
) -> tuple[pd.DataFrame, dict]:
    missing = set(REQUIRED) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns in {year}: {sorted(missing)}")
    x = frame.copy()
    input_rows = len(x)
    x = x.drop_duplicates()
    exact_duplicates = input_rows - len(x)
    x["GAME_ID"] = x["GAME_ID"].astype("int64").astype(str).str.zfill(10)
    if x.duplicated(["GAME_ID", "GAME_EVENT_ID"]).any():
        raise ValueError(f"Conflicting duplicate shot-event IDs in {year}")
    if x[REQUIRED].isna().any().any():
        raise ValueError(f"Missing required shot values in {year}")
    if season_type not in {"po", "rg"}:
        raise ValueError("season_type must be po or rg")
    if not x["_season"].eq(year).all() or not x["_season_type"].eq(season_type).all():
        raise ValueError(f"Incorrect season or season type in {year}")
    if not x["SHOT_ATTEMPTED_FLAG"].eq(1).all():
        raise ValueError(f"Non-field-goal-attempt records in {year}")
    if not x["SHOT_MADE_FLAG"].isin([0, 1]).all():
        raise ValueError(f"Invalid make/miss flag in {year}")
    if not x["SHOT_TYPE"].isin(["2PT Field Goal", "3PT Field Goal"]).all():
        raise ValueError(f"Unrecognized shot type in {year}")
    pattern = (
        rf"004{str(year)[-2:]}00[1-4][0-7][1-7]"
        if season_type == "po"
        else rf"002{str(year)[-2:]}\d{{5}}"
    )
    if not x["GAME_ID"].str.fullmatch(pattern).all():
        raise ValueError(f"Unexpected playoff game IDs in {year}")
    unknown_regions = set(x["SHOT_ZONE_BASIC"]) - set(REGIONS)
    if unknown_regions:
        raise ValueError(f"Unmapped shot zones in {year}: {unknown_regions}")
    x["season_start"] = year
    x["season"] = season_label(year)
    x["game_date"] = pd.to_datetime(x["GAME_DATE"].astype(str), format="%Y%m%d", errors="raise")
    x["series_id"] = x["GAME_ID"].str[:-1]
    x["game_number"] = x["GAME_ID"].str[-1].astype(int)
    x["round"] = x["GAME_ID"].str[7].astype(int)
    x["region"] = x["SHOT_ZONE_BASIC"].map(REGIONS)
    x["three_made"] = x["SHOT_MADE_FLAG"] * x["SHOT_TYPE"].eq("3PT Field Goal").astype(int)
    x["three_attempted"] = x["SHOT_TYPE"].eq("3PT Field Goal").astype(int)
    return x, {
        "raw_shots": input_rows,
        "exact_duplicate_shots_removed": exact_duplicates,
        "shots": len(x),
        "backcourt_shots": int(x["region"].eq("backcourt").sum()),
    }


def build_team_games(shots: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    records = []
    for game_id, group in shots.groupby("GAME_ID", sort=True):
        reasons = []
        if group["TEAM_ID"].nunique() != 2:
            reasons.append("not_exactly_two_teams")
        if group["game_date"].nunique() != 1:
            reasons.append("inconsistent_game_date")
        for _, team in group.groupby("TEAM_ID"):
            if team["TEAM_NAME"].nunique() != 1:
                reasons.append("inconsistent_team_name")
            if not {1, 2, 3, 4}.issubset(set(team["PERIOD"])):
                reasons.append("team_missing_regulation_period")
        records.append(
            {
                "game_id": game_id,
                "season": group["season"].iloc[0],
                "series_id": group["series_id"].iloc[0],
                "round": int(group["round"].iloc[0]),
                "game_number": int(group["game_number"].iloc[0]),
                "game_date": group["game_date"].iloc[0],
                "shot_rows": len(group),
                "team_count": group["TEAM_ID"].nunique(),
                "usable": not reasons,
                "exclusion_reason": ";".join(sorted(set(reasons))),
            }
        )
    games = pd.DataFrame(records)
    good = shots[shots["GAME_ID"].isin(games.loc[games["usable"], "game_id"])].copy()
    if good.empty:
        raise ValueError("No games pass the structural checks")
    keys = [
        "season_start",
        "season",
        "series_id",
        "round",
        "GAME_ID",
        "game_number",
        "game_date",
        "TEAM_ID",
    ]
    offense = good.groupby(keys, as_index=False).agg(
        opponent_name=("TEAM_NAME", "first"),
        opponent_fga=("SHOT_MADE_FLAG", "size"),
        opponent_fgm=("SHOT_MADE_FLAG", "sum"),
        opponent_3pm=("three_made", "sum"),
        opponent_3pa=("three_attempted", "sum"),
    )
    counts = pd.crosstab([good["GAME_ID"], good["TEAM_ID"]], good["region"]).reindex(
        columns=REGION_NAMES, fill_value=0
    )
    counts.columns = [f"opponent_{name}_attempts" for name in counts.columns]
    offense = offense.merge(counts.reset_index(), on=["GAME_ID", "TEAM_ID"], validate="one_to_one")
    defenders = offense[["GAME_ID", "TEAM_ID", "opponent_name"]].rename(
        columns={"TEAM_ID": "defending_team_id", "opponent_name": "defending_team_name"}
    )
    tg = offense.merge(defenders, on="GAME_ID", validate="many_to_many")
    tg = tg[tg["TEAM_ID"].ne(tg["defending_team_id"])].copy()
    tg = tg.rename(columns={"TEAM_ID": "opponent_id", "GAME_ID": "game_id"})
    tg["opponent_efg"] = (tg["opponent_fgm"] + 0.5 * tg["opponent_3pm"]) / tg["opponent_fga"]
    for name in REGION_NAMES:
        tg[f"opponent_{name}_share"] = tg[f"opponent_{name}_attempts"] / tg["opponent_fga"]
    shares = [f"opponent_{name}_share" for name in REGION_NAMES]
    if not np.allclose(tg[shares].sum(axis=1), 1):
        raise ValueError("Shot shares do not sum to one")
    if len(tg) != 2 * int(games["usable"].sum()):
        raise ValueError("Expected exactly two defending-team rows per usable game")

    series_records = []
    for series_id, group in games.groupby("series_id", sort=True):
        group = group.sort_values("game_number")
        numbers = group["game_number"].tolist()
        game_shots = shots[shots["series_id"].eq(series_id)]
        consistent_teams = game_shots["TEAM_ID"].nunique() == 2
        contiguous = numbers == list(range(1, max(numbers) + 1))
        chronological = group["game_date"].is_monotonic_increasing and group["game_date"].is_unique
        valid_series = bool(consistent_teams and chronological)
        first_four = valid_series and set([1, 2, 3, 4]).issubset(
            set(group.loc[group["usable"], "game_number"])
        )
        series_records.append(
            {
                "season": group["season"].iloc[0],
                "series_id": series_id,
                "round": int(group["round"].iloc[0]),
                "observed_games": len(group),
                "usable_games": int(group["usable"].sum()),
                "observed_game_numbers": ",".join(map(str, numbers)),
                "contiguous_from_game_1": contiguous,
                "length_between_4_and_7": 4 <= len(group) <= 7,
                "consistent_two_teams": consistent_teams,
                "dates_in_game_order": chronological,
                "series_valid_for_pairing": valid_series,
                "first_four_usable": first_four,
            }
        )
    series = pd.DataFrame(series_records)
    valid_ids = set(series.loc[series["series_valid_for_pairing"], "series_id"])
    invalid = games["series_id"].isin(set(series["series_id"]) - valid_ids)
    games.loc[invalid, "usable"] = False
    games.loc[invalid, "exclusion_reason"] = games.loc[invalid, "exclusion_reason"].map(
        lambda reason: ";".join(filter(None, [reason, "invalid_series_structure"]))
    )
    tg = tg[tg["series_id"].isin(valid_ids)].copy()
    series.loc[~series["series_valid_for_pairing"], "usable_games"] = 0
    tg = tg.sort_values(["series_id", "defending_team_id", "game_number"]).reset_index(drop=True)
    return tg, games, series


def build_next_game_observations(team_games: pd.DataFrame) -> pd.DataFrame:
    keys = ["season_start", "series_id", "defending_team_id", "opponent_id", "game_number"]
    current = team_games.copy()
    features = ["opponent_efg"] + [f"opponent_{name}_share" for name in REGION_NAMES]
    previous = team_games[keys + ["game_id"] + features].copy()
    previous["game_number"] += 1
    previous = previous.rename(
        columns={"game_id": "previous_game_id", **{c: f"previous_{c}" for c in features}}
    )
    current = current.merge(previous, on=keys, how="left", validate="one_to_one")
    current["has_previous_game"] = current["previous_game_id"].notna()
    for feature in features:
        current[f"change_{feature}"] = current[feature] - current[f"previous_{feature}"]

    following = team_games[keys + ["game_id", "game_date", "opponent_efg"]].copy()
    following["game_number"] -= 1
    following = following.rename(
        columns={
            "game_id": "next_game_id",
            "game_date": "next_game_date",
            "opponent_efg": "target_next_opponent_efg",
        }
    )
    result = current.merge(following, on=keys, how="inner", validate="one_to_one")
    if not result["next_game_date"].gt(result["game_date"]).all():
        raise ValueError("Next game is not strictly later than the current game")
    result["target_efg_improvement"] = result["opponent_efg"] - result["target_next_opponent_efg"]
    result["split"] = np.where(result["season_start"] <= 2022, "development", "test")
    return result.reset_index(drop=True)


def run(args: argparse.Namespace) -> None:
    if args.start_season > args.end_season:
        raise ValueError("start-season must not exceed end-season")
    years = list(range(args.start_season, args.end_season + 1))
    manifest = download_seasons(years, args.raw_dir, args.offline)
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    all_shots, shot_audits = [], {}
    for year in years:
        shots, stats = normalize_shots(pd.read_parquet(args.raw_dir / f"po_{year}.parquet"), year)
        all_shots.append(shots)
        shot_audits[season_label(year)] = stats
    shots = pd.concat(all_shots, ignore_index=True)
    team_games, games, series = build_team_games(shots)
    observations = build_next_game_observations(team_games)
    summaries = []
    for year in years:
        label = season_label(year)
        g = games[games["season"].eq(label)]
        s = series[series["season"].eq(label)]
        tg = team_games[team_games["season"].eq(label)]
        obs = observations[observations["season"].eq(label)]
        missing_slots = sum(
            max(map(int, v.split(","))) - len(v.split(",")) for v in s["observed_game_numbers"]
        )
        summaries.append(
            {
                "season": label,
                **shot_audits[label],
                "observed_games": len(g),
                "usable_games": int(g["usable"].sum()),
                "excluded_games": int((~g["usable"]).sum()),
                "series": len(s),
                "team_game_rows": len(tg),
                "next_game_rows": len(obs),
                "next_game_rows_with_previous": int(obs["has_previous_game"].sum()),
                "distinct_game_transitions": len(
                    obs[["game_id", "next_game_id"]].drop_duplicates()
                ),
                "first_four_team_series": 2 * int(s["first_four_usable"].sum()),
                "missing_game_slots_within_observed_series": missing_slots,
                "split": "development" if year <= 2022 else "test",
            }
        )
    summary = pd.DataFrame(summaries)
    for _, s in series.iterrows():
        subset = observations[observations["series_id"].eq(s["series_id"])]
        if (
            s["series_valid_for_pairing"]
            and s["contiguous_from_game_1"]
            and s["usable_games"] == s["observed_games"]
        ):
            if len(subset) != 2 * (s["observed_games"] - 1):
                raise ValueError(f"Next-game count formula failed for {s['series_id']}")
            if int(subset["has_previous_game"].sum()) != 2 * (s["observed_games"] - 2):
                raise ValueError(f"Previous/current/next count formula failed for {s['series_id']}")
    team_games.to_parquet(args.processed_dir / "playoff_team_games.parquet", index=False)
    observations.to_parquet(args.processed_dir / "next_game_observations.parquet", index=False)
    summary.to_csv(args.report_dir / "sample_size_by_season.csv", index=False)
    games.to_csv(args.report_dir / "game_audit.csv", index=False)
    series.to_csv(args.report_dir / "series_audit.csv", index=False)
    games.loc[~games["usable"]].to_csv(args.report_dir / "excluded_games.csv", index=False)
    round_counts = (
        series.groupby(["season", "round"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=[1, 2, 3, 4], fill_value=0)
    )
    expected_round_counts = [8, 4, 2, 1]
    warnings = []
    for label, row in round_counts.iterrows():
        if row.tolist() != expected_round_counts:
            warnings.append(
                f"{label}: observed round counts {row.tolist()}, expected {expected_round_counts}"
            )
    if (~series["contiguous_from_game_1"]).any():
        warnings.append(
            "Missing game numbers within observed series; exact joins omit affected transitions."
        )
    if (~series["length_between_4_and_7"]).any():
        warnings.append("Some observed series lengths fall outside 4-7 games.")
    if (~games["usable"]).any():
        warnings.append("Some games failed structural checks; see excluded_games.csv.")
    numeric = summary.select_dtypes(include="number").sum()
    split_counts = summary.groupby("split")[
        [
            "usable_games",
            "series",
            "team_game_rows",
            "next_game_rows",
            "next_game_rows_with_previous",
        ]
    ].sum()
    summary_json = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": DATASET,
        "revision": REVISION,
        "source_files": manifest,
        "totals": {key: int(value) for key, value in numeric.items()},
        "split_counts": split_counts.to_dict(orient="index"),
        "definitions": {
            "usable_game": "Two teams, consistent date/name, field-goal records in every regulation period for both teams, consistent series teams and chronological game order.",
            "next_game_row": "One defending team at game t, with a structurally usable game t+1 in the same series.",
            "next_game_row_with_previous": "A next-game row also having a structurally usable game t-1 in the same series.",
            "first_four_team_series": "One defending-team series with usable games 1,2,3,4.",
        },
        "limitations": [
            "Internal shot-data checks do not certify complete shot coverage against independent official box scores or a schedule.",
            "A missing final game can evade within-series gap checks; observed series lengths are not independently certified.",
            "Both defending-team rows for a transition and rows within a series are dependent.",
            "Backcourt shots are retained as a sixth region; they are not dropped or folded into above-break threes.",
            "Regular-season baselines and home/away context have not been implemented yet.",
            "Missing next-game targets after series end are excluded; this is conditional on another game occurring.",
        ],
        "warnings": warnings,
        "seasons": summary.to_dict(orient="records"),
    }
    (args.report_dir / "audit_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n")
    columns = [
        "season",
        "usable_games",
        "series",
        "team_game_rows",
        "next_game_rows",
        "next_game_rows_with_previous",
    ]
    print("\n" + summary[columns].to_string(index=False))
    print("\nTOTALS", numeric.to_json())
    for warning in warnings:
        print("WARNING:", warning)
    print(
        "\nCounts pass internal checks only; independent schedule/box-score reconciliation remains outstanding."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download playoff shots and audit the sample available for next-game prediction.\n\nSeason arguments are START years: 2015 means the 2015-16 season.\nThe source revision is pinned; downloaded files are verified against its SHA-256s."
    )
    parser.add_argument("--start-season", type=int, default=2015)
    parser.add_argument("--end-season", type=int, default=2024)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Verify cached downloads and rebuild without network access",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
