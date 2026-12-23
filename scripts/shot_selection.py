import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from scripts.prepare_model_inputs import MODELED_REGIONS as R, CURRENT, REGULAR, BASELINE
from scripts.validation import ROOT, DATA, splits
from scripts.robustness import weights, N, SEED

OUT = ROOT / "reports/shot_selection"
PROCESSED = ROOT / "data/processed"


def shares(x):
    a = np.maximum(np.asarray(x, dtype=float), 0)
    total = a.sum(axis=1, keepdims=True)
    if not np.isfinite(a).all() or (total <= 0).any():
        raise ValueError("Invalid distribution")
    return a / total


def history(g):
    keys = ["series_id", "defending_team_id"]
    g = g.loc[g.shooting_verified].sort_values(keys + ["game_number"]).copy()
    cols = [f"opponent_{r}_attempts" for r in R]
    g[R] = shares(g[cols])
    g[["history_" + r for r in R]] = shares(g.groupby(keys)[cols].cumsum())
    g = g.set_index(["game_id", "defending_team_id"])
    if not g.index.is_unique:
        raise ValueError("Duplicate team game")
    return g


def inputs(include_test=False):
    limit = 2024 if include_test else 2022
    meta = pd.read_parquet(
        DATA / "metadata_levels.parquet",
        filters=None if include_test else [("split", "=", "development")],
    )
    g = history(
        pd.read_parquet(
            PROCESSED / "playoff_team_games_with_context.parquet",
            filters=[("season_start", "<=", limit)],
        )
    )
    a, b = [
        g.loc[pd.MultiIndex.from_arrays([meta[k], meta.defending_team_id])].set_axis(meta.index)
        for k in ["game_id", "next_game_id"]
    ]
    if not (
        a.game_number.add(1).eq(b.game_number)
        & a.series_id.eq(meta.series_id)
        & b.series_id.eq(meta.series_id)
        & b.opponent_id.eq(meta.opponent_id)
        & a.opponent_id.eq(meta.opponent_id)
        & a.game_date.lt(b.game_date)
    ).all():
        raise ValueError("Invalid next game")
    x = pd.read_parquet(
        DATA / "X_levels.parquet", filters=[("row_id", "in", meta.index.tolist())]
    ).loc[meta.index]
    for cols in [CURRENT, REGULAR[:5], REGULAR[5:]]:
        x[cols] = shares(x[cols])
    np.testing.assert_allclose(x[CURRENT], a[R])
    h = ["history_" + r for r in R]
    x[h] = a[h]
    rs = pd.read_parquet(
        PROCESSED / "regular_season_baselines.parquet", filters=[("season_start", "<=", limit)]
    )
    league = (
        rs[["offensive_" + r + "_share" for r in R]]
        .mul(rs.profile_fga, axis=0)
        .groupby(rs.season_start)
        .sum()
    )
    return meta, x, b[R], shares(league.loc[meta.season_start]), h


def forecasts(x, y, league, h, train, valid):
    v = x.loc[valid]
    off, defense = v[REGULAR[:5]].values, v[REGULAR[5:]].values
    yield "offense", off
    yield "defense", defense
    yield "average", (off + defense) / 2
    yield "additive", shares(off + defense - league[x.index.get_indexer(valid)])
    yield "previous", v[CURRENT].values
    yield "series", v[h].values
    full = REGULAR + BASELINE + CURRENT + h
    for name, cols in [("season", REGULAR), ("context", REGULAR + BASELINE), ("full", full)]:
        parts = [("scale", StandardScaler(), [c for c in cols if c != "round"])]
        if "round" in cols:
            parts.append(("round", OneHotEncoder(handle_unknown="ignore"), ["round"]))
        prep = ColumnTransformer(parts)
        t = prep.fit_transform(x.loc[train, cols])
        z = prep.transform(v[cols])
        models = {
            "ridge_" + name: Ridge(alpha=100),
            "lasso_" + name: Lasso(alpha=0.002, max_iter=20000),
        }
        if name == "full":
            models.update(
                forest=RandomForestRegressor(
                    n_estimators=150, min_samples_leaf=10, max_features=0.7, random_state=SEED
                ),
                boosting=MultiOutputRegressor(
                    GradientBoostingRegressor(
                        n_estimators=80, learning_rate=0.05, max_depth=2, random_state=SEED
                    )
                ),
            )
        for key, model in models.items():
            yield key, shares(model.fit(t, y.loc[train]).predict(z))


def main():
    meta, x, y, league, h = inputs()
    folds = pd.read_parquet(DATA / "fold_membership_levels.parquet")
    records = []
    for fold, train, valid in splits(meta, folds):
        for name, pred in forecasts(x, y, league, h, train, valid):
            d = meta.loc[valid, ["series_id", "opponent_id", "next_game_id"]].copy()
            d["fold"], d["model"] = fold, name
            d[["actual_" + r for r in R]] = y.loc[valid]
            d[["pred_" + r for r in R]] = pred
            records.append(d.reset_index())
    result = pd.concat(records, ignore_index=True)
    errs = {}
    rows, regions, intervals = [], [], []
    for name, d in result.groupby("model"):
        d = d.sort_values("row_id").reset_index(drop=True)
        if not errs:
            base = d[["row_id", "series_id", "fold"]]
            w = weights(base, N, np.random.default_rng(SEED))
        assert base.equals(d[base.columns]) and d.row_id.is_unique
        e = 100 * (d[["pred_" + r for r in R]].values - d[["actual_" + r for r in R]].values)
        errs[name] = np.abs(e).mean(axis=1)
        for fold in ["pooled", *sorted(d.fold.unique())]:
            a = e if fold == "pooled" else e[d.fold.eq(fold)]
            rows.append(
                dict(
                    model=name,
                    fold=fold,
                    rows=len(a),
                    mae_pp=np.abs(a).mean(),
                    rmse_pp=np.sqrt((a * a).mean()),
                    tv_pp=np.abs(a).sum(axis=1).mean() / 2,
                )
            )
        for region, values in zip(R, e.T):
            regions.append(
                dict(
                    model=name,
                    region=region,
                    mae_pp=np.abs(values).mean(),
                    rmse_pp=np.sqrt((values**2).mean()),
                    bias_pp=values.mean(),
                )
            )
    for name, error in errs.items():
        for ref in [
            "offense",
            "average",
            "additive",
            "ridge_season",
            "ridge_context",
            "lasso_season",
            "lasso_context",
        ]:
            if ref == name:
                continue
            diff = error - errs[ref]
            lo, hi = np.quantile((w @ diff) / w.sum(axis=1), [0.025, 0.975])
            intervals.append(
                dict(model=name, reference=ref, delta_mae_pp=diff.mean(), lower=lo, upper=hi)
            )
    OUT.mkdir(exist_ok=True)
    for file, data in [
        ("scores", rows),
        ("regions", regions),
        ("paired", intervals),
        ("predictions", result),
    ]:
        pd.DataFrame(data).to_csv(OUT / (file + ".csv"), index=False)
    print(
        pd.DataFrame(rows)
        .query("fold == 'pooled'")
        .sort_values("mae_pp")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
