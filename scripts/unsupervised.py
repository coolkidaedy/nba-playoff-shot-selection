from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.audit_playoffs import ROOT, REGION_NAMES

OUT = ROOT / "reports/unsupervised"
REGIONS = REGION_NAMES[:-1]
KEY = ["series_id", "defending_team_id"]
SEED = 4241


def profiles(data):
    d = data.loc[data.season_start.le(2022) & data.shooting_verified].copy()
    d = d.sort_values(KEY + ["game_number"]).reset_index(drop=True)
    counts = d[[f"opponent_{r}_attempts" for r in REGIONS]].to_numpy(float)
    if not np.allclose(counts.sum(1) + d.opponent_backcourt_attempts, d.opponent_fga):
        raise ValueError("Inconsistent shot counts")
    shares = counts / counts.sum(1, keepdims=True)
    if not np.isfinite(shares).all():
        raise ValueError("Invalid regional shares")
    d[REGIONS] = shares
    return d


def trajectories(d):
    first = d[d.game_number.le(4)].sort_values(KEY + ["game_number"])
    if first.duplicated(KEY + ["game_number"]).any():
        raise ValueError("Duplicate trajectory game")
    valid = first.groupby("series_id").game_number.transform("size").eq(8)
    full = first[valid]
    x = full[REGIONS].to_numpy().reshape(-1, 4, len(REGIONS))
    ids = full.loc[full.game_number.eq(1), KEY + ["season", "defending_team_name", "opponent_name"]]
    if len(ids) != len(x) or not np.array_equal(full.game_number, np.tile(np.arange(1, 5), len(x))):
        raise ValueError("Incomplete first four games")
    return ids.reset_index(drop=True), x


def hosvd(x):
    factors = []
    for mode, size in enumerate(x.shape):
        a = np.moveaxis(x, mode, 0).reshape(size, -1)
        u = np.linalg.svd(a, full_matrices=False)[0]
        u *= np.sign(u[np.abs(u).argmax(axis=0), np.arange(u.shape[1])])
        factors.append(u)
    return factors


def reconstruct(x, factors, ranks):
    a, b, c = [u[:, :r] for u, r in zip(factors, ranks)]
    core = np.einsum("ijk,ia,jb,kc->abc", x, a, b, c, optimize=True)
    return core, np.einsum("abc,ia,jb,kc->ijk", core, a, b, c, optimize=True)


def time_strength(x):
    a = x.transpose(1, 0, 2).reshape(4, -1)
    return np.linalg.eigvalsh(a @ a.T)[-1] / np.square(a).sum()


def tensor_analysis(d):
    ids, raw = trajectories(d)
    ids.to_csv(OUT / "trajectory_index.csv", index=False)
    x = 100 * (raw - raw.mean(axis=1, keepdims=True))
    factors = hosvd(x)
    rows = []
    for rank in [(1, 1, 1), (2, 2, 2), (3, 2, 3), (5, 3, 4)]:
        core, fitted = reconstruct(x, factors, rank)
        rows.append(
            dict(
                rank=str(rank),
                retained=1 - np.square(x - fitted).sum() / np.square(x).sum(),
                rmse_pp=np.sqrt(np.square(x - fitted).mean()),
            )
        )
        if rank == (3, 2, 3):
            np.savez(
                OUT / "tucker.npz",
                shares=raw,
                centered_pp=x,
                core=core,
                series=factors[0][:, :3],
                games=factors[1][:, :2],
                regions=factors[2][:, :3],
                reconstructed_pp=fitted,
            )
    pd.DataFrame(rows).to_csv(OUT / "tensor_ranks.csv", index=False)
    for label, u, names in zip(["games", "regions"], factors[1:], [range(1, 5), REGIONS]):
        pd.DataFrame(u[:, :-1], index=names).to_csv(OUT / f"tensor_{label}.csv", index_label=label)
    rng = np.random.default_rng(SEED)
    observed = time_strength(x)
    null = []
    for _ in range(999):
        order = rng.random((len(ids) // 2, 4)).argsort(axis=1).repeat(2, axis=0)
        null.append(time_strength(np.take_along_axis(x, order[:, :, None], axis=1)))
    p = (1 + np.sum(np.array(null) >= observed)) / (len(null) + 1)
    pd.DataFrame(
        [dict(trajectories=len(ids), observed=observed, null_mean=np.mean(null), permutation_p=p)]
    ).to_csv(OUT / "time_order.csv", index=False)
    pd.DataFrame(raw.mean(axis=0) * 100, columns=REGIONS, index=range(1, 5)).to_csv(
        OUT / "game_means.csv", index_label="game"
    )
    return factors[1][:, :2], observed, p


def cluster(z, method, k):
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(z)
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(z)


def analyze(d):
    z = StandardScaler().fit_transform(d[REGIONS])
    pca = PCA(svd_solver="full").fit(z)
    pcs = [f"PC{i}" for i in range(1, 6)]
    pd.DataFrame(pca.components_.T, index=REGIONS, columns=pcs).to_csv(OUT / "pca_axes.csv")
    ratios = pca.explained_variance_ratio_
    pd.DataFrame(dict(component=pcs, variance=ratios, cumulative=ratios.cumsum())).to_csv(
        OUT / "pca_variance.csv", index=False
    )
    result = d[
        KEY + ["game_id", "season", "game_number", "defending_team_name", "opponent_name"] + REGIONS
    ].copy()
    result[pcs] = pca.transform(z)
    rng = np.random.default_rng(SEED)
    series = d.series_id.unique()
    masks = [
        d.series_id.isin(rng.choice(series, int(0.8 * len(series)), replace=False)).to_numpy()
        for _ in range(20)
    ]
    metrics, centers = [], []
    for method in ["kmeans", "ward"]:
        for k in range(2, 6):
            labels = cluster(z, method, k)
            name = f"{method}_{k}"
            result[name] = labels + 1
            stability = [adjusted_rand_score(labels[m], cluster(z[m], method, k)) for m in masks]
            metrics.append(
                dict(
                    solution=name,
                    silhouette=silhouette_score(z, labels),
                    median_ari=np.median(stability),
                    min_size=np.bincount(labels).min(),
                )
            )
            means = d.groupby(labels + 1)[REGIONS].mean() * 100
            means["size"] = np.bincount(labels)
            means["solution"] = name
            centers.append(means.rename_axis("cluster").reset_index())
    table = pd.DataFrame(metrics).sort_values("silhouette", ascending=False)
    table.to_csv(OUT / "cluster_quality.csv", index=False)
    centers = pd.concat(centers)
    centers.to_csv(OUT / "centroids_pct.csv", index=False)
    result.to_csv(OUT / "assignments.csv", index=False)
    best = table.iloc[0].solution
    return result, ratios, best, centers[centers.solution.eq(best)]


@threadpool_limits.wrap(limits=1)
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(ROOT / "data/processed/playoff_team_games_with_context.parquet")
    d = profiles(data)
    points, ratios, best, centers = analyze(d)
    time_axes, strength, p = tensor_analysis(d)
    plot(points, ratios, best, centers, time_axes, strength, p)


def plot(points, ratios, best, centers, time_axes, strength, p):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
    colors = ["teal", "darkorange", "slateblue", "crimson", "steelblue"]
    for i, group in points.groupby(best):
        axes[0].scatter(group.PC1, group.PC2, color=colors[i - 1], s=9, alpha=0.42)
        values = centers.loc[centers.cluster.eq(i), REGIONS].iloc[0]
        axes[1].barh(
            np.arange(5) + (i - (len(centers) + 1) / 2) * 0.8 / len(centers),
            values,
            height=0.78 / len(centers),
            color=colors[i - 1],
            label=f"Group {i} (n={len(group)})",
        )
    axes[0].set(
        title="Shot profiles in PCA space",
        xlabel=f"PC1 ({ratios[0]:.1%})",
        ylabel=f"PC2 ({ratios[1]:.1%})",
    )
    axes[1].set_yticks(range(5), ["Rim", "Other paint", "Midrange", "Corner 3", "Above break 3"])
    axes[1].set(
        title=best.split("_")[0].capitalize() + " group averages", xlabel="Share of attempts (%)"
    )
    axes[1].legend(
        frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2
    )
    for i in range(2):
        axes[2].plot(
            range(1, 5),
            time_axes[:, i],
            marker="o",
            label=f"Time axis {i+1}",
            color=["navy", "indianred"][i],
        )
    axes[2].axhline(0, color="grey", lw=0.6)
    axes[2].set(
        title=f"First time axis captures {strength:.1%} (p={p:.3f})",
        xlabel="Game in series",
        ylabel="Time factor weight",
        xticks=range(1, 5),
    )
    axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle("NBA playoff shot selection  |  2015–16 through 2022–23", fontsize=16)
    fig.savefig(OUT / "profiles.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
