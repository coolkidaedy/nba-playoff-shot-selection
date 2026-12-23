import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.freeze_shot_selection import FINAL, LOCK
from scripts.shot_selection import inputs
from scripts.evaluate import forecasts


def main():
    plan = json.loads(LOCK.read_text())
    meta, x, y, league, h = inputs()
    assert set(meta.season_start) == set(plan["train"])
    assert meta.split.eq("development").all() and len(meta) == 1062
    predictions = forecasts(x, y, league, h, meta.index, meta.index, plan["settings"])
    train = {}
    for key, p in predictions.items():
        np.testing.assert_allclose(p.sum(axis=1), 1)
        assert p.min() >= 0
        train[key] = 100 * np.abs(p - y.values).mean()
    scores = pd.read_csv(FINAL / "comparison.csv", index_col="model")
    assert set(scores.index) == set(train)
    scores["train"] = pd.Series(train)
    scores = scores[["train", "validation", "test"]]
    scores.to_csv(FINAL / "training_errors.csv")
    print(scores.round(6))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
