import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.audit_playoffs import REGION_NAMES, ROOT


BASELINE = [
    "opponent_efg",
    "series_to_date_opponent_efg",
    "rs_opponent_offensive_efg",
    "rs_defending_defensive_efg",
    "rs_opponent_win_pct",
    "rs_defending_win_pct",
    "next_game_number",
    "round",
    "series_margin",
    "defending_won_current_game",
    "defending_facing_elimination",
    "opponent_facing_elimination",
    "next_defending_home_court",
    "next_neutral_site",
    "rest_days_before_next_game",
]
MODELED_REGIONS = [r for r in REGION_NAMES if r != "backcourt"]
CURRENT = [f"opponent_{r}_share" for r in MODELED_REGIONS]
REGULAR = [f"rs_opponent_offensive_{r}_share" for r in MODELED_REGIONS] + [
    f"rs_defending_defensive_{r}_share" for r in MODELED_REGIONS
]
CHANGES = ["change_opponent_efg"] + [f"change_opponent_{r}_share" for r in MODELED_REGIONS]
TARGETS = ["target_next_opponent_efg", "target_efg_improvement"]
METADATA = [
    "game_id",
    "next_game_id",
    "previous_game_id",
    "season_start",
    "season",
    "series_id",
    "defending_team_id",
    "opponent_id",
    "game_date",
    "next_game_date",
    "split",
    "eligible_level_model",
    "eligible_change_model",
    "rs_opponent_profile_game_fraction",
    "rs_defending_profile_game_fraction",
]


def expanding_folds(metadata, validation_years=(2018, 2019, 2020, 2021, 2022)):
    if metadata.index.name != "row_id" or not metadata.index.is_unique:
        raise ValueError("Metadata must have a unique row_id index")
    if metadata.groupby("series_id")["season_start"].nunique().gt(1).any():
        raise ValueError("A series spans multiple seasons")
    if metadata.groupby("series_id")["split"].nunique().gt(1).any():
        raise ValueError("A series crosses development/test")
    development = metadata[metadata["split"].eq("development")]
    rows, summary = [], []
    for year in validation_years:
        train = development[development["season_start"].lt(year)]
        valid = development[development["season_start"].eq(year)]
        if train.empty or valid.empty:
            raise ValueError(f"No training or validation data for season {year}")
        if train["season_start"].max() >= valid["season_start"].min():
            raise ValueError("Chronological fold ordering violated")
        if not set(train["series_id"]).isdisjoint(valid["series_id"]):
            raise ValueError("A series appears on both sides of a fold")
        if train["next_game_date"].max() >= valid["game_date"].min():
            raise ValueError("Training outcomes overlap validation prediction dates")
        for role, subset in [("train", train), ("validation", valid)]:
            rows.extend({"row_id": row_id, "fold": year, "role": role} for row_id in subset.index)
        summary.append(
            {
                "fold": year,
                "train_start_season": int(train["season_start"].min()),
                "train_end_season": int(train["season_start"].max()),
                "validation_season": year,
                "train_rows": len(train),
                "validation_rows": len(valid),
                "train_series": train["series_id"].nunique(),
                "validation_series": valid["series_id"].nunique(),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(summary)


def export_dataset(frame, name, features, output_dir):
    frame = frame.sort_values(
        ["season_start", "series_id", "game_number", "defending_team_id"]
    ).copy()
    frame["row_id"] = frame["game_id"].astype(str) + ":" + frame["defending_team_id"].astype(str)
    frame = frame.set_index("row_id")
    if not frame.index.is_unique:
        raise ValueError("Duplicate defending-team game row IDs")
    x = frame[features].astype(float)
    y = frame[TARGETS].astype(float)
    metadata = frame[METADATA].copy()
    if not np.isfinite(x.to_numpy()).all() or not np.isfinite(y.to_numpy()).all():
        raise ValueError(f"Non-finite predictors or targets in {name}")
    if set(x.columns) & set(TARGETS):
        raise ValueError("Target column included in predictors")
    if not frame["eligible_level_model"].all():
        raise ValueError("Unverified source rows included in model inputs")
    if name == "changes" and not frame["eligible_change_model"].all():
        raise ValueError("Unverified previous games included in change inputs")
    if (
        not metadata["split"]
        .eq(np.where(metadata["season_start"].le(2022), "development", "test"))
        .all()
    ):
        raise ValueError("Unexpected final holdout split")
    membership, folds = expanding_folds(metadata)
    x.to_parquet(output_dir / f"X_{name}.parquet")
    y.to_parquet(output_dir / f"y_{name}.parquet")
    metadata.to_parquet(output_dir / f"metadata_{name}.parquet")
    membership.to_parquet(output_dir / f"fold_membership_{name}.parquet", index=False)
    folds.insert(0, "dataset", name)
    return {
        "rows": len(frame),
        "predictors": len(features),
        "split_rows": metadata.groupby("split").size().to_dict(),
    }, folds


def run(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    experiments = {
        "baseline": BASELINE,
        "baseline_plus_current_profiles": BASELINE + CURRENT,
        "baseline_plus_current_and_regular_profiles": BASELINE + CURRENT + REGULAR,
        "baseline_plus_current_and_changes": BASELINE + CURRENT + CHANGES,
    }
    inputs, fold_summaries = {}, []
    for name, source, features in [
        ("levels", "model_observations.parquet", BASELINE + CURRENT + REGULAR),
        ("changes", "model_change_observations.parquet", BASELINE + CURRENT + REGULAR + CHANGES),
    ]:
        frame = pd.read_parquet(args.processed_dir / source)
        inputs[name], folds = export_dataset(frame, name, features, args.output_dir)
        fold_summaries.append(folds)
    summary = pd.concat(fold_summaries, ignore_index=True)
    summary.to_csv(args.report_dir / "chronological_validation_folds.csv", index=False)
    catalog = {
        "datasets": inputs,
        "experiments": experiments,
        "categorical_predictors": ["round"],
        "primary_target": TARGETS[0],
        "secondary_target": TARGETS[1],
        "reference_region": "backcourt",
        "validation_season_starts": [2018, 2019, 2020, 2021, 2022],
        "final_test_season_starts": [2023, 2024],
        "instructions": [
            "X, y and metadata share a unique row_id index. Use row_id membership to select folds.",
            "No transformations were fitted. Fit scaling and round encoding on each training fold, then transform validation/test.",
            "Use explicit experiment columns; never train on all numeric columns of the enriched data.",
            "Compare changes against levels on the changes dataset so they share the same observations.",
            "All preprocessing, PCA, clustering and model tuning must be nested in development folds.",
            "Keep 2023-24 and 2024-25 untouched until final evaluation. Do not use these rows to choose features or hyperparameters.",
            "Series are the minimum resampling/grouping unit for uncertainty, not individual team-game rows.",
        ],
    }
    (args.report_dir / "model_inputs_manifest.json").write_text(
        json.dumps(catalog, indent=2) + "\n"
    )
    print(json.dumps(inputs, indent=2))
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(
        description="Export unscaled predictor/target tables and expanding-season validation folds.\n\nNo scaling, imputation, encoding, feature selection, or model fitting happens\nhere. Those operations must be fitted inside each training fold."
    )
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/model_inputs")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
