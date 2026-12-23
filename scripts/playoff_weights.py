import numpy as np
import pandas as pd

from scripts.audit_playoffs import normalize_shots
from scripts.shot_selection import (
    OUT,
    ROOT,
    R,
    REGULAR,
    DATA,
    inputs,
    shares,
    splits,
    weights,
    SEED,
    N,
)

GRID = np.arange(101) / 100
MODELS = ["offense", "additive", "series", "blend_offense", "blend_additive", "lasso_full"]


def fit_weight(base, recent, actual):
    loss = [np.abs(base + w * (recent - base) - actual).mean() for w in GRID]
    return GRID[np.argmin(loss)]


def consistency(year, audit):
    valid = audit[audit.season_start.eq(year)].groupby("game_id").shooting_matches_nba.all()
    shots, _ = normalize_shots(pd.read_parquet(ROOT / f"data/raw/{year}.parquet"), year, "rg")
    s = shots[shots.GAME_ID.isin(valid[valid].index)]
    counts = pd.crosstab([s.TEAM_ID, s.GAME_ID], s.region)[R]
    season = counts.groupby(level=0).transform("sum")
    dev = pd.Series(100 * np.abs(shares(counts) - shares(season)).mean(axis=1), index=counts.index)
    team = dev.groupby(level=0).mean()
    assert len(team) == 30
    return pd.DataFrame(
        dict(
            fold=year,
            opponent_id=team.index,
            volatility=team.values,
            group=np.where(team <= team.median(), "steady", "variable"),
        )
    )


def main():
    meta, x, y, league, h = inputs()
    folds = pd.read_parquet(DATA / "fold_membership_levels.parquet")
    saved = pd.read_csv(OUT / "predictions.csv", dtype={"series_id": str})
    audit = pd.read_csv(
        ROOT / "reports/regular_season_shooting_reconciliation.csv", dtype={"game_id": str}
    )
    offense = x[REGULAR[:5]].values
    bases = dict(offense=offense, additive=shares(offense + x[REGULAR[5:]].values - league))
    recent = x[h].values
    results, fitted, predictions = [], [], []
    for year, train, valid in splits(meta, folds):
        t, v = [meta.index.get_indexer(i) for i in [train, valid]]
        assert meta.iloc[t].season_start.max() < year
        d = meta.loc[valid, ["series_id", "opponent_id"]].copy()
        d["fold"] = year
        d["game"] = x.loc[valid, "next_game_number"].astype(int)
        candidates = {}
        for name, base in bases.items():
            w = fit_weight(base[t], recent[t], y.values[t])
            fitted.append(dict(fold=year, base=name, train=len(t), valid=len(v), series_weight=w))
            candidates["blend_" + name] = base[v] + w * (recent[v] - base[v])
        for name in MODELS:
            if name in candidates:
                pred = candidates[name]
            else:
                a = saved[saved.model.eq(name)].set_index("row_id").loc[valid]
                np.testing.assert_allclose(a[["actual_" + r for r in R]], y.values[v])
                pred = a[["pred_" + r for r in R]].values
                if name != "lasso_full":
                    np.testing.assert_allclose(
                        pred, recent[v] if name == "series" else bases[name][v]
                    )
            d[name] = 100 * np.abs(pred - y.values[v]).mean(axis=1)
            if name in candidates:
                p = pd.DataFrame(pred, index=valid, columns=R)
                predictions.append(p.assign(model=name, fold=year).reset_index())
        c = consistency(year, audit)
        results.append(d.reset_index().merge(c, on=["fold", "opponent_id"], validate="many_to_one"))
    d = pd.concat(results, ignore_index=True)
    assert len(d) == 684 and d.row_id.is_unique and d.series_id.nunique() == 75
    d["complete"] = d.groupby(["series_id", "opponent_id"]).game.transform("nunique").eq(6)
    d.to_csv(OUT / "recency_errors.csv", index=False)
    pd.concat(predictions).to_csv(OUT / "blend_predictions.csv", index=False)
    pd.DataFrame(fitted).to_csv(OUT / "weights.csv", index=False)
    for label, a, keys in [
        ("game", d, ["game"]),
        ("seven", d[d.complete], ["game"]),
        ("consistency", d, ["group"]),
        ("team", d, ["fold", "opponent_id", "group", "volatility"]),
        ("season", d, ["fold"]),
    ]:
        g = a.groupby(keys)
        g[MODELS].mean().assign(rows=g.size(), series_count=g.series_id.nunique()).to_csv(
            OUT / f"by_{label}.csv"
        )
    draws = weights(d, N, np.random.default_rng(SEED))
    summary = []
    for m in MODELS:
        for ref in ["offense", "additive", "lasso_full"]:
            diff = (d[m] - d[ref]).values
            lo, hi = np.quantile((draws @ diff) / draws.sum(axis=1), [0.025, 0.975])
            summary.append(
                dict(model=m, reference=ref, mae=d[m].mean(), delta=diff.mean(), lower=lo, upper=hi)
            )
    pd.DataFrame(summary).to_csv(OUT / "recency_comparisons.csv", index=False)


if __name__ == "__main__":
    main()
