import numpy as np
import pandas as pd

from scripts.shot_selection import OUT, R, DATA, weights, N, SEED


def main():
    p = pd.read_csv(OUT / "predictions.csv")
    d = pd.read_csv(OUT / "recency_errors.csv").set_index("row_id")
    folds = pd.read_parquet(DATA / "fold_membership_levels.parquet")
    f = folds.loc[folds.role.eq("validation")].set_index("row_id")
    assert f.index.is_unique and d.index.is_unique and set(f.index) == set(d.index)
    np.testing.assert_array_equal(f.loc[d.index, "fold"], d.fold)
    assert d.fold.max() == 2022 and d.series_id.nunique() == 75
    pred = ["pred_" + r for r in R]
    actual = ["actual_" + r for r in R]
    a = p[p.model.eq("additive")].set_index("row_id").loc[d.index]
    y = a[actual].values
    m = a[pred].values
    s = p[p.model.eq("series")].set_index("row_id").loc[d.index, pred].values
    fit = pd.read_csv(OUT / "weights.csv").query("base == 'additive'").set_index("fold")
    w = fit.loc[d.fold, "series_weight"].values[:, None]
    blend = (1 - w) * m + w * s
    logged = (
        pd.read_csv(OUT / "blend_predictions.csv")
        .query("model == 'blend_additive'")
        .set_index("row_id")
    )
    np.testing.assert_allclose(blend, logged.loc[d.index, R].values)
    for key, forecast in [("additive", m), ("series", s), ("blend_additive", blend)]:
        np.testing.assert_allclose(forecast.sum(axis=1), 1)
        np.testing.assert_allclose(100 * np.abs(y - forecast).mean(axis=1), d[key])
    assert d.groupby(["series_id", "opponent_id"]).game.nunique().eq(6).sum() == 32
    d["equal"] = 100 * np.abs(y - (m + s) / 2).mean(axis=1)
    d["difference"] = d.blend_additive - d.equal
    draws = weights(d.reset_index(), N, np.random.default_rng(SEED))
    lo, hi = np.quantile(draws @ d.difference.values / draws.sum(axis=1), [0.025, 0.975])
    cols = ["equal", "blend_additive", "difference"]
    out = d.groupby("fold")[cols].mean()
    out.loc["pooled"] = d[cols].mean()
    out.loc["pooled", ["lower", "upper"]] = [lo, hi]
    out.to_csv(OUT / "equal_weight_check.csv")
    print(out.round(5))


if __name__ == "__main__":
    main()
