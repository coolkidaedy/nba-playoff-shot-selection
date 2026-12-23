import numpy as np
import pandas as pd


from scripts.unsupervised import (
    KEY,
    REGIONS,
    ROOT,
    SEED,
    hosvd,
    profiles,
    reconstruct,
    time_strength,
    trajectories,
)

OUT = ROOT / "reports/robustness"
N = 10000


def adjust(x, venue):
    centered = x - x.mean(axis=1, keepdims=True)
    h = venue - venue.mean(axis=1, keepdims=True)
    if not np.any(h):
        raise ValueError("No within-series venue variation")
    slope = np.einsum("ij,ijk->k", h, centered) / np.square(h).sum()
    return centered - h[:, :, None] * slope, slope


def interval(values):
    return np.quantile(values, [0.025, 0.975], axis=0)


def tensor():
    d = profiles(pd.read_parquet(ROOT / "data/processed/playoff_team_games_with_context.parquet"))
    ids, raw = trajectories(d)
    games = d.merge(ids[KEY], on=KEY).query("game_number <= 4").sort_values(KEY + ["game_number"])
    if not games.iloc[::4][KEY].reset_index(drop=True).equals(ids[KEY]):
        raise ValueError("Trajectory order mismatch")
    venue = np.where(
        games.current_neutral_site, 0, np.where(games.current_defending_home_court, 0.5, -0.5)
    ).reshape(-1, 4)
    if (
        not np.array_equal(venue[::2], -venue[1::2])
        or not ids.series_id.groupby(ids.index // 2).nunique().eq(1).all()
    ):
        raise ValueError("Unpaired series")
    x = raw * 100
    centered = x - x.mean(axis=1, keepdims=True)
    residual, slope = adjust(x, venue)
    neutral = (venue == 0).all(axis=1)
    ranks = [(1, 1, 1), (2, 2, 2), (3, 2, 3), (5, 3, 4)]
    rows = []
    for label, a in [
        ("original", centered),
        ("adjusted", residual),
        ("nonneutral_adjusted", residual[~neutral]),
        ("neutral", residual[neutral]),
    ]:
        factors = hosvd(a)
        axis = factors[1][:, 0]
        if axis[:2].sum() < 0:
            axis = -axis
        for rank in ranks:
            core, fit = reconstruct(a, factors, rank)
            rows.append(
                dict(
                    sample=label,
                    series=len(a) // 2,
                    rank=str(rank),
                    strength=time_strength(a),
                    retained=1 - np.square(a - fit).sum() / np.square(a).sum(),
                    rmse_pp=np.sqrt(np.square(a - fit).mean()),
                    **{f"game_{i+1}": v for i, v in enumerate(axis)},
                )
            )
            if label == "adjusted" and rank == (3, 2, 3):
                np.savez(
                    OUT / "adjusted_tucker.npz",
                    residual_pp=a,
                    venue=venue,
                    core=core,
                    series=factors[0][:, :3],
                    games=factors[1][:, :2],
                    regions=factors[2][:, :3],
                    reconstructed_pp=fit,
                )
    ids.to_csv(OUT / "trajectory_index.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "tensor_comparison.csv", index=False)
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(N):
        idx = (2 * rng.integers(len(ids) // 2, size=(len(ids) // 2, 1)) + np.arange(2)).ravel()
        a, beta = adjust(x[idx], venue[idx])
        before, after = time_strength(centered[idx]), time_strength(a)
        samples.append([*beta, before, after, after - before])
    lo, hi = interval(samples)
    before, after = time_strength(centered), time_strength(residual)
    pd.DataFrame(
        dict(
            measure=REGIONS + ["original_strength", "adjusted_strength", "change_in_strength"],
            estimate=[*slope, before, after, after - before],
            lower=lo,
            upper=hi,
        )
    ).to_csv(OUT / "tensor_intervals.csv", index=False)


def weights(meta, n, rng):
    codes, names = pd.factorize(meta.series_id)
    counts = np.zeros((n, len(names)), dtype=int)
    for fold in meta.fold.unique():
        group = np.unique(codes[meta.fold.eq(fold)])
        counts[:, group] = rng.multinomial(len(group), np.full(len(group), 1 / len(group)), size=n)
    return counts[:, codes]


def metrics(y, pred, w):
    total = w.sum(axis=1)
    err = pred - y
    mse = w @ (err**2) / total
    variance = w @ (y**2) / total - (w @ y / total) ** 2
    return np.column_stack([100 * w @ np.abs(err) / total, 100 * np.sqrt(mse), 1 - mse / variance])
