import numpy as np
import pandas as pd

from scripts.nested_selection import DEST, OUT, R


def main():
    df = pd.read_csv(DEST / "predictions.csv")
    grid = pd.read_csv(DEST / "search.csv")
    losses = pd.read_csv(DEST / "losses.csv")
    reference = pd.read_csv(OUT / "recency_errors.csv").set_index("row_id")
    schedule = pd.read_csv(DEST / "schedule.csv")
    assert (pd.to_datetime(schedule.last_train) < pd.to_datetime(schedule.first_valid)).all()
    assert set(df.fold) == set(range(2018, 2023))
    assert len(grid) == 2250 and grid.selected.sum() == 40
    for (year, model), rows in grid.groupby(["outer", "model"]):
        prior = losses[(losses.year < year) & (losses.model == model)]
        assert set(prior.year) == set(range(2016, year))
        scores = prior.groupby("setting")[["error", "n"]].sum()
        ratios = scores.error / scores.n
        np.testing.assert_allclose(rows.inner_mae, ratios.loc[rows.setting])
        winner = rows[rows.selected]
        assert len(winner) == 1
        np.testing.assert_allclose(winner.inner_mae, ratios.min())
    y = df[["actual_" + r for r in R]].values
    pred = df[["pred_" + r for r in R]].values
    for matrix in (y, pred):
        assert (matrix >= 0).all()
        np.testing.assert_allclose(matrix.sum(axis=1), 1)
    np.testing.assert_allclose(np.abs(pred - y).mean(axis=1) * 100, df.mae, atol=1e-10)
    np.testing.assert_array_equal(df.fold, reference.loc[df.row_id, "fold"])
    np.testing.assert_array_equal(df.series_id, reference.loc[df.row_id, "series_id"])
    assert df.groupby("model").row_id.nunique().eq(684).all()
    assert not df.duplicated(["model", "row_id"]).any()
    assert df.groupby("row_id")[["actual_" + r for r in R]].nunique().eq(1).all().all()
    df["game"] = reference.loc[df.row_id, "game"].values
    grouped = df.groupby(["model", "game"]).mae.agg(["size", "mean"])
    grouped.to_csv(DEST / "by_game.csv")
    print(grouped.loc[["matchup_nested", "stage_nested"]])
    print(len(df), "forecasts checked")


if __name__ == "__main__":
    main()
