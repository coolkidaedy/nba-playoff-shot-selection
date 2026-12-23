import json

import pandas as pd

from scripts.nested_selection import DEST, choose
from scripts.playoff_weights import fit_weight
from scripts.shot_selection import OUT, REGULAR, inputs, shares

FINAL = OUT / "final"
LOCK = FINAL / "frozen.json"


def main():
    scores = pd.read_csv(DEST / "comparison.csv", index_col="model").pooled
    primary = scores.idxmin()
    assert primary == "stage_nested"
    grid = choose(pd.read_csv(DEST / "losses.csv", dtype={"setting": str}), 2023)
    selected = grid[grid.selected].set_index("model").setting.to_dict()
    meta, x, y, league, h = inputs()
    assert len(meta) == 1062 and meta.season_start.max() == 2022
    m = shares(x[REGULAR[:5]].values + x[REGULAR[5:]].values - league)
    selected["original"] = float(fit_weight(m, x[h].values, y.values))
    plan = dict(
        primary=primary,
        metric="pooled regional MAE in percentage points",
        reference="matchup",
        settings=selected,
        train=list(range(2015, 2023)),
        test=[2023, 2024],
        refit_between_test_seasons=False,
    )
    FINAL.mkdir(exist_ok=True)
    if LOCK.exists() and json.loads(LOCK.read_text()) != plan:
        raise ValueError("Selection changed since freeze")
    if not LOCK.exists():
        LOCK.write_text(json.dumps(plan, indent=2) + "\n")
    print(LOCK.read_text())


if __name__ == "__main__":
    main()
