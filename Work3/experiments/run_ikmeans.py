"""
G-Means (Task 5). Sweeps alpha, k_max and min_split_size with k_init=1, and also runs k_init=2
with a k-means++ start. 5 seeds per config. At the end it compares G-Means with plain K-Means, so
run_kmeans.py has to be run first.

With k_init=1 G-Means is deterministic, so its std over seeds is 0. On the one-hot encoded datasets
the projections are almost never Gaussian and k_max ends up being what stops it.

Usage: python experiments/run_ikmeans.py [dataset ...]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from algorithms.ikmeans import GMeans
from core.plotting import plot_metric_curve
from core.runner import add_json_columns, load_results, results_dir, run_sweeps

ALPHAS = [0.0001, 0.001, 0.01, 0.05]
K_MAX = {
    "glass":       [10, 20],
    "hypothyroid": [10, 20, 30],
    "soybean":     [20, 30, 40],
}
MIN_SPLIT_SIZES = [25, 50]
SEEDS = [0, 1, 2, 3, 4]


def build_grid(dataset):
    grid = [{"alpha": a, "k_init": 1, "k_max": km, "min_split_size": ms}
            for a in ALPHAS for km in K_MAX[dataset] for ms in MIN_SPLIT_SIZES]
    grid += [{"alpha": a, "k_init": 2, "k_max": K_MAX[dataset][-1], "min_split_size": 25} for a in ALPHAS]
    return grid


def load_tables(dataset):
    summary, runs = load_results("ikmeans", dataset)
    add_json_columns(summary, "params_json", ["alpha", "k_init", "k_max", "min_split_size"])
    add_json_columns(runs, "extra_json", ["k_found", "hit_k_max", "k_history"])
    stats = runs.groupby("config_id").agg(k_found_mean=("k_found", "mean"), k_found_std=("k_found", "std"),
                                          hit_k_max_rate=("hit_k_max", "mean")).reset_index()
    return summary.merge(stats, on="config_id", how="left"), runs


def plot_sweep(dataset):
    summary, runs = load_tables(dataset)
    plot_dir = results_dir("ikmeans", dataset) / "plots"

    #effect of alpha (k_init=1, min_split_size=25), one line per k_max
    base = summary[(summary["k_init"] == 1) & (summary["min_split_size"] == 25)]
    for value, fname, title in [("k_found_mean", "k_found_vs_alpha.png", "K found vs alpha"),
                                ("silhouette_mean", "silhouette_vs_alpha.png", "Silhouette vs alpha"),
                                ("ari_mean", "ari_vs_alpha.png", "ARI vs alpha (post-hoc)")]:
        wide = base.pivot_table(index="alpha", columns="k_max", values=value)
        wide.columns = [f"k_max={c}" for c in wide.columns]
        wide = wide.reset_index()
        wide["alpha_label"] = wide["alpha"].map(lambda a: f"{a:g}")
        plot_metric_curve(wide, "alpha_label", [c for c in wide.columns if c.startswith("k_max=")],
                          f"G-Means - {dataset}: {title}", plot_dir / fname,
                          x_label="alpha (Anderson-Darling significance level)")

    #K after every split round for the best config (first seed)
    best = summary[summary["is_best"]].iloc[0]
    history = runs[runs["config_id"] == best["config_id"]].iloc[0]["k_history"]
    plot_metric_curve(pd.DataFrame({"round": range(len(history)), "K": history}), "round", ["K"],
                      f"G-Means - {dataset}: K after each split round (best config)",
                      plot_dir / "k_history_best.png", x_label="split round")

    cols = ["alpha", "k_init", "k_max", "min_split_size", "k_found_mean", "hit_k_max_rate",
            "silhouette_mean", "davies_bouldin_mean", "ari_mean", "runtime_sec_mean"]
    print(f"\n  G-Means results for {dataset} (k_init=1, min_split_size=25):")
    print(base.sort_values(["k_max", "alpha"])[cols].round(4).to_string(index=False))
    print(f"\n  Best config (by silhouette): {best['params_json']} -> K={round(best['n_clusters_found_mean'])}, "
          f"silhouette={best['silhouette_mean']:.3f}, ari={best['ari_mean']:.3f}")


def compare_with_kmeans(dataset):
    """Compares the best G-Means run with plain K-Means at the closest K, and with the best
    K-Means config overall.
    """
    km, _ = load_results("kmeans", dataset)
    add_json_columns(km, "params_json", ["n_clusters", "init", "metric"])
    km_random = km[(km["init"] == "random") & (km["metric"] == "sqeuclidean")]
    gm = load_tables(dataset)[0]
    best_gm = gm[gm["is_best"]].iloc[0]
    k = round(best_gm["n_clusters_found_mean"])
    same_k = km_random.iloc[(km_random["n_clusters"] - k).abs().argsort()[:1]].iloc[0]

    metrics = ["n_clusters_found_mean", "silhouette_mean", "davies_bouldin_mean",
               "ari_mean", "nmi_mean", "f1_macro_mean", "runtime_sec_mean"]
    table = pd.DataFrame({
        "G-Means (best)": best_gm[metrics],
        f"K-Means random, K={same_k['n_clusters']}": same_k[metrics],
        "K-Means (best config)": km[km["is_best"]].iloc[0][metrics],
    }).T.astype(float).round(4)
    table.to_csv(results_dir("ikmeans", dataset) / "ikm_vs_kmeans.csv")
    print(f"\n  IKM vs K-Means on {dataset}:\n{table.to_string()}")


def after_sweep(dataset):
    plot_sweep(dataset)
    compare_with_kmeans(dataset)


if __name__ == "__main__":
    run_sweeps("ikmeans", GMeans, build_grid, SEEDS, after=after_sweep)
