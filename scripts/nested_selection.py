from itertools import product

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from scripts.shot_selection import (
    BASELINE,
    CURRENT,
    DATA,
    N,
    OUT,
    R,
    REGULAR,
    SEED,
    inputs,
    shares,
    splits,
    weights,
)

DEST = OUT / "nested"
FIXED = {"ridge": "100", "lasso": "0.002", "forest": "None/10/0.7", "boosting": "2/0.05/80"}
ORIGINAL = {
    "ridge": "ridge_full",
    "lasso": "lasso_full",
    "forest": "forest",
    "boosting": "boosting",
}
GRID = np.arange(101) / 100


def windows(meta):
    rows = []
    for year in range(2016, 2023):
        for role, mask in [
            ("train", meta.season_start < year),
            ("validation", meta.season_start == year),
        ]:
            rows.append(pd.DataFrame(dict(fold=year, role=role, row_id=meta.index[mask])))
    return list(splits(meta, pd.concat(rows, ignore_index=True)))


def candidates(x, y, train, valid):
    prep = ColumnTransformer(
        [
            ("scale", StandardScaler(), [c for c in x if c != "round"]),
            ("round", OneHotEncoder(handle_unknown="ignore"), ["round"]),
        ]
    )
    a = prep.fit_transform(x.loc[train])
    b = prep.transform(x.loc[valid])
    t = y.loc[train].values
    for alpha in [1, 10, 30, 100, 300, 1000, 3000, 10000]:
        yield "ridge", str(alpha), shares(Ridge(alpha=alpha).fit(a, t).predict(b))
    for alpha in [0.0001, 0.00025, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.01]:
        yield "lasso", str(alpha), shares(Lasso(alpha=alpha, max_iter=250000).fit(a, t).predict(b))
    for depth, leaf, fraction in product([4, None], [5, 10, 30], [0.7, 1.0]):
        model = RandomForestRegressor(
            n_estimators=150,
            max_depth=depth,
            min_samples_leaf=leaf,
            max_features=fraction,
            random_state=SEED,
        )
        yield "forest", f"{depth}/{leaf}/{fraction}", shares(model.fit(a, t).predict(b))
    for depth, rate in product([1, 2, 3], [0.05, 0.1]):
        steps = {n: [] for n in [40, 80, 120]}
        for col in t.T:
            model = GradientBoostingRegressor(
                n_estimators=120, max_depth=depth, learning_rate=rate, random_state=SEED
            ).fit(a, col)
            for n, p in enumerate(model.staged_predict(b), 1):
                if n in steps:
                    steps[n].append(p.copy())
        for n, cols in steps.items():
            yield "boosting", f"{depth}/{rate}/{n}", shares(np.column_stack(cols))


def choose(losses, year):
    old = losses[losses.year < year]
    if old.empty or old.year.min() != 2016 or old.year.max() != year - 1:
        raise ValueError("Incomplete inner folds")
    totals = old.groupby(["model", "setting"], sort=False)[["error", "n"]].sum().reset_index()
    totals["inner_mae"] = totals.error / totals.n
    totals["outer"] = year
    totals["selected"] = ~totals.sort_values("inner_mae", kind="stable").duplicated("model")
    return totals


def main():
    meta, x, y, league, h = inputs()
    x = x[REGULAR + BASELINE + CURRENT + h]
    base = shares(x[REGULAR[:5]].values + x[REGULAR[5:]].values - league)
    estimates = {"matchup": base, "offense": x[REGULAR[:5]].values}
    history = x[h].values
    official = {
        year: (set(t), set(v))
        for year, t, v in splits(meta, pd.read_parquet(DATA / "fold_membership_levels.parquet"))
    }
    scores, predictions, selections, schedule = [], [], [], []
    DEST.mkdir(exist_ok=True)
    for year, t, v in windows(meta):
        print(year, flush=True)
        idx = meta.index.get_indexer(v)
        schedule.append(
            dict(
                year=year,
                train=len(t),
                validate=len(v),
                last_train=meta.loc[t].next_game_date.max(),
                first_valid=meta.loc[v].game_date.min(),
            )
        )
        if year >= 2018:
            assert (set(t), set(v)) == official[year]
            inner = choose(pd.DataFrame(scores), year)
            selections.append(inner)
            selected = inner[inner.selected].set_index("model").setting.to_dict()

        def record(model, setting, pred, mask=None):
            if mask is None:
                mask = np.ones(len(v), dtype=bool)
            err = np.abs(pred[mask] - target[mask]).mean(axis=1) * 100
            scores.append(
                dict(year=year, model=model, setting=setting, error=err.sum(), n=len(err))
            )
            if year >= 2018 and model in FIXED:
                if selected[model] == setting:
                    save(model, pred)
                if FIXED[model] == setting:
                    save(model + "_fixed", pred)

        def save(name, pred):
            frame = meta.loc[v, ["series_id"]].copy()
            frame["fold"], frame["model"] = year, name
            frame[["actual_" + r for r in R]] = target
            frame[["pred_" + r for r in R]] = pred
            frame["mae"] = 100 * np.abs(target - pred).mean(axis=1)
            predictions.append(frame.reset_index())

        target = y.loc[v].values
        for model, setting, pred in candidates(x, y, t, v):
            record(model, setting, pred)
        second = x.loc[v, "next_game_number"].values == 2
        for label, m in estimates.items():
            for w in GRID:
                pred = (1 - w) * m[idx] + w * history[idx]
                record(label, str(w), pred)
                if label == "matchup":
                    record("game2", str(w), pred, second)
                    record("later", str(w), pred, ~second)
            if year >= 2018:
                w = float(selected[label])
                save(label + "_nested", (1 - w) * m[idx] + w * history[idx])
        if year >= 2018:
            w = np.where(second, float(selected["game2"]), float(selected["later"]))[:, None]
            save("stage_nested", (1 - w) * base[idx] + w * history[idx])
            save("equal", 0.5 * (base[idx] + history[idx]))
            save("series", history[idx])
            save("matchup", base[idx])
    pd.DataFrame(schedule).to_csv(DEST / "schedule.csv", index=False)
    pd.DataFrame(scores).to_csv(DEST / "losses.csv", index=False)
    grid = pd.concat(selections)
    grid.to_csv(DEST / "search.csv", index=False)
    grid[grid.selected].to_csv(DEST / "selected.csv", index=False)
    data = pd.concat(predictions, ignore_index=True)
    data.to_csv(DEST / "predictions.csv", index=False)
    compare(data)


def compare(data):
    e = data.pivot(index=["row_id", "series_id", "fold"], columns="model", values="mae")
    assert len(e) == 684 and not e.isna().any().any()
    original = pd.read_csv(OUT / "predictions.csv")
    for model, name in ORIGINAL.items():
        d = original[original.model.eq(name)].set_index("row_id").loc[e.index.get_level_values(0)]
        diff = d[["actual_" + r for r in R]].values - d[["pred_" + r for r in R]].values
        np.testing.assert_allclose(e[model + "_fixed"], np.abs(diff).mean(axis=1) * 100, atol=1e-9)
    e["original_blend"] = (
        pd.read_csv(OUT / "recency_errors.csv")
        .set_index("row_id")
        .loc[e.index.get_level_values(0), "blend_additive"]
        .values
    )
    summary = e.groupby(level="fold").mean().T
    summary["pooled"] = e.mean()
    summary.sort_values("pooled").to_csv(DEST / "comparison.csv")
    draws = weights(e.reset_index(), N, np.random.default_rng(SEED))
    rows = []
    for name in e:
        for ref in ["matchup_nested", "original_blend", "equal", "matchup", name + "_fixed"]:
            if ref not in e or ref == name:
                continue
            delta = (e[name] - e[ref]).values
            lo, hi = np.quantile((draws @ delta) / draws.sum(axis=1), [0.025, 0.975])
            rows.append(dict(model=name, reference=ref, delta=delta.mean(), lower=lo, upper=hi))
    pd.DataFrame(rows).to_csv(DEST / "intervals.csv", index=False)
    print(summary.sort_values("pooled").round(4))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
