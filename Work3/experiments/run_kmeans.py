"""
K-Means (Task 4). Sweeps K, the metric and the init, 5 seeds per config. We pick K with internal
criteria only (elbow on the SSE and silhouette). ARI is plotted just for the discussion.

Usage: python experiments/run_kmeans.py [dataset ...]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from algorithms.kmeans import KMeans
from core.plotting import plot_metric_curve
from core.runner import add_json_columns, load_results, results_dir, run_sweeps

# around the number of classes: glass 6, hypothyroid 4, soybean 19
K_GRID = {
    "glass":       [2, 3, 4, 5, 6, 7, 8, 9, 10],
    "hypothyroid": [2, 3, 4, 5, 6, 7, 8, 9, 10],
    "soybean":     [2, 4, 6, 8, 10, 12, 15, 19, 22, 25],
}
METRICS = ["sqeuclidean", "manhattan"]
INITS = ["random", "kmeans++"]
SEEDS = [0, 1, 2, 3, 4]


def build_grid(dataset):
    return [{"n_clusters": k, "init": init, "metric": metric, "max_iter": 300, "tol": 1e-4}
            for metric in METRICS for init in INITS for k in K_GRID[dataset]]


def elbow_k(ks, sse):
    """Takes the elbow as the point of the normalised SSE curve that is farthest from the straight
    line between its two ends.
    """
    ks = np.asarray(ks, dtype=float)
    sse = np.asarray(sse, dtype=float)
    x = (ks - ks.min()) / (ks.max() - ks.min())
    y = (sse - sse.min()) / (sse.max() - sse.min() + 1e-12)
    p1, p2 = np.array([x[0], y[0]]), np.array([x[-1], y[-1]])
    line = (p2 - p1) / np.linalg.norm(p2 - p1)
    pts = np.stack([x, y], axis=1) - p1
    return int(ks[np.abs(pts[:, 0] * line[1] - pts[:, 1] * line[0]).argmax()])


def plot_sweep(dataset):
    summary, runs = load_results("kmeans", dataset)
    add_json_columns(summary, "params_json", ["n_clusters", "init", "metric"])
    summary["k"] = summary["n_clusters"]
    summary["variant"] = summary["init"] + " / " + summary["metric"]
    add_json_columns(runs, "extra_json", ["sse", "n_iter"])
    stats = runs.groupby("config_id").agg(sse_mean=("sse", "mean"), sse_std=("sse", "std"),
                                          n_iter_mean=("n_iter", "mean")).reset_index()
    summary = summary.merge(stats, on="config_id", how="left")
    plot_dir = results_dir("kmeans", dataset) / "plots"
    variants = sorted(summary["variant"].unique())

    curves = [
        ("sse_mean",            "elbow_sse.png",           "Elbow: SSE vs K (mean of 5 seeds)"),
        ("silhouette_mean",     "silhouette_vs_k.png",     "Silhouette vs K (higher is better)"),
        ("davies_bouldin_mean", "davies_bouldin_vs_k.png", "Davies-Bouldin vs K (lower is better)"),
        ("ari_mean",            "ari_vs_k.png",            "ARI vs K (post-hoc, uses y_true)"),
        ("sse_std",             "sse_std_vs_k.png",        "Seed stability: std of SSE vs K"),
        ("n_iter_mean",         "iterations_vs_k.png",     "Iterations to converge vs K"),
        ("runtime_sec_mean",    "runtime_vs_k.png",        "Runtime (s) vs K"),
    ]
    for value, fname, title in curves:
        wide = summary.pivot_table(index="k", columns="variant", values=value).reset_index()
        plot_metric_curve(wide, "k", [v for v in variants if v in wide.columns], f"K-Means - {dataset}: {title}",
                          plot_dir / fname, x_label="K (n_clusters)")

    print(f"\n  K selection for {dataset} (internal criteria only):")
    print(f"  {'variant':<26}{'elbow K':>8}{'best-silhouette K':>19}{'silhouette':>12}")
    for v in variants:
        sub = summary[summary["variant"] == v].sort_values("k")
        best = sub.loc[sub["silhouette_mean"].idxmax()]
        print(f"  {v:<26}{elbow_k(sub['k'], sub['sse_mean']):>8}{int(best['k']):>19}{best['silhouette_mean']:>12.3f}")

    sq = summary[summary["metric"] == "sqeuclidean"]
    table = sq.pivot_table(index="k", columns="variant", values=["sse_mean", "sse_std", "ari_mean"]).round(3)
    print(f"\n  random vs k-means++ (sqeuclidean), mean over 5 seeds:\n{table.to_string()}")


if __name__ == "__main__":
    run_sweeps("kmeans", KMeans, build_grid, SEEDS, after=plot_sweep)
