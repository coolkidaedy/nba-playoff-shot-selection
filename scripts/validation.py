from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/model_inputs"


def splits(meta, folds):
    if folds.duplicated(["fold", "row_id"]).any():
        raise ValueError("Duplicate fold assignment")
    for year, group in folds.groupby("fold"):
        train, valid = [
            group.loc[group.role.eq(role), "row_id"] for role in ["train", "validation"]
        ]
        a, b = meta.loc[train], meta.loc[valid]
        if (
            a.empty
            or b.empty
            or not meta.loc[group.row_id, "split"].eq("development").all()
            or not b.season_start.eq(year).all()
            or a.season_start.max() >= year
            or a.next_game_date.max() >= b.game_date.min()
            or set(a.series_id).intersection(b.series_id)
        ):
            raise ValueError("Invalid temporal split")
        yield year, train, valid


def scores(frame, keys):
    rows = []
    for group, part in frame.groupby(keys):
        error = part.prediction - part.actual
        mse = (error**2).mean()
        rows.append(
            dict(
                zip(keys, group),
                rows=len(part),
                mae_pp=100 * error.abs().mean(),
                rmse_pp=100 * np.sqrt(mse),
                r2=1 - mse / part.actual.var(ddof=0),
            )
        )
    return pd.DataFrame(rows)
