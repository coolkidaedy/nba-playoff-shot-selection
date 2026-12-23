import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from scripts.freeze_shot_selection import FINAL, LOCK
from scripts.nested_selection import DEST
from scripts.shot_selection import BASELINE, CURRENT, N, R, REGULAR, SEED, inputs, shares, weights


def partition(meta, plan):
    a = meta[meta.split.eq("development")]
    b = meta[meta.split.eq("test")]
    if (
        sorted(a.season_start.unique()) != plan["train"]
        or sorted(b.season_start.unique()) != plan["test"]
        or a.next_game_date.max() >= b.game_date.min()
        or not meta.index.is_unique
        or set(a.series_id) & set(b.series_id)
        or len(a) + len(b) != len(meta)
    ):
        raise ValueError("Contaminated partition")
    return a.index, b.index


def forecasts(x, train_y, league, h, t, v, c):
    z = x.loc[v]
    o = z[REGULAR[:5]].values
    m = shares(o + z[REGULAR[5:]].values - league[x.index.get_indexer(v)])
    s = z[h].values
    w = np.where(z.next_game_number.eq(2), float(c["game2"]), float(c["later"]))[:, None]
    predictions = dict(
        matchup=m,
        series=s,
        equal=(m + s) / 2,
        stage_nested=m + w * (s - m),
        original_blend=m + c["original"] * (s - m),
        matchup_nested=m + float(c["matchup"]) * (s - m),
        offense_nested=o + float(c["offense"]) * (s - o),
    )
    depth, leaf, frac = c["forest"].split("/")
    levels, rate, steps = c["boosting"].split("/")
    models = dict(
        ridge=Ridge(alpha=float(c["ridge"])),
        lasso=Lasso(alpha=float(c["lasso"]), max_iter=250000),
        forest=RandomForestRegressor(
            n_estimators=150,
            random_state=SEED,
            max_depth=None if depth == "None" else int(depth),
            min_samples_leaf=int(leaf),
            max_features=float(frac),
        ),
        boosting=MultiOutputRegressor(
            GradientBoostingRegressor(
                max_depth=int(levels),
                learning_rate=float(rate),
                n_estimators=int(steps),
                random_state=SEED,
            )
        ),
    )
    cols = REGULAR + BASELINE + CURRENT + h
    prep = ColumnTransformer(
        [
            ("scale", StandardScaler(), [k for k in cols if k != "round"]),
            ("round", OneHotEncoder(handle_unknown="ignore"), ["round"]),
        ]
    )
    a = prep.fit_transform(x.loc[t, cols])
    b = prep.transform(z[cols])
    for name, model in models.items():
        predictions[name] = shares(model.fit(a, train_y.values).predict(b))
    return predictions


def main():
    plan = json.loads(LOCK.read_text())
    meta, x, y, league, h = inputs(include_test=True)
    t, v = partition(meta, plan)
    assert (len(t), len(v)) == (1062, 272)
    pred = forecasts(x, y.loc[t], league, h, t, v, plan["settings"])
    info = meta.loc[
        v, ["season", "season_start", "series_id", "opponent_id", "next_game_id"]
    ].copy()
    info["game"] = x.loc[v, "next_game_number"]
    assert info.series_id.nunique() == 30 and info.next_game_id.nunique() == 136
    records = []
    for key, p in pred.items():
        np.testing.assert_allclose(p.sum(axis=1), 1)
        assert p.min() >= 0
        d = info.assign(model=key)
        d[["pred_" + r for r in R]] = p
        d[["actual_" + r for r in R]] = y.loc[v]
        d["mae"] = np.abs(p - y.loc[v].values).mean(axis=1) * 100
        records.append(d.reset_index())
    df = pd.concat(records, ignore_index=True)
    df.to_csv(FINAL / "predictions.csv", index=False)
    errors = df.pivot(index="row_id", columns="model", values="mae").loc[v]
    comp = df.groupby(["model", "season"]).mae.mean().unstack()
    comp["validation"] = pd.read_csv(DEST / "comparison.csv", index_col="model").pooled
    comp["test"] = errors.mean()
    comp["change"] = comp.test - comp.validation
    comp.to_csv(FINAL / "comparison.csv")
    df.groupby(["model", "game"]).mae.agg(["size", "mean"]).to_csv(FINAL / "by_game.csv")
    draws = weights(info.rename(columns={"season_start": "fold"}), N, np.random.default_rng(SEED))
    rows = []
    for model in errors:
        delta = errors[model] - errors[plan["primary"]]
        lo, hi = np.quantile(draws @ delta.values / draws.sum(axis=1), [0.025, 0.975])
        rows.append(
            dict(
                comparator=model,
                reduction=delta.mean(),
                relative_pct=100 * delta.mean() / errors[model].mean(),
                lower=lo,
                upper=hi,
            )
        )
    intervals = pd.DataFrame(rows)
    intervals.to_csv(FINAL / "intervals.csv", index=False)
    print(comp.round(5), intervals.round(5), sep="\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
