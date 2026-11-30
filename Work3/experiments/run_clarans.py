"""
CLARANS (Task 6). We sweep K and the metric with num_local=2 and a max_neighbour that depends on
the dataset, then check how num_local and max_neighbour matter at one K. 5 seeds per config.

Usage: python experiments/run_clarans.py [dataset ...]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algorithms.clarans import CLARANS
from core.plotting import plot_metric_curve, plot_param_heatmap
from core.runner import add_json_columns, load_results, results_dir, run_sweeps, unique

K_GRID = {
    "glass":       [2, 3, 4, 5, 6, 7, 8, 9, 10],
    "hypothyroid": [2, 3, 4, 5, 6, 7, 8],
    "soybean":     [2, 4, 6, 8, 10, 12, 15, 19, 22],
}
METRICS = ["euclidean", "manhattan", "cosine"]
NUM_LOCAL = 2
#scaled with n, Ng & Han suggest max(250, 1.25% of k(n-k)), which is too slow here
MAX_NEIGHBOUR = {"glass": 25, "hypothyroid": 100, "soybean": 50}

SENSITIVITY_K = {"glass": 6, "hypothyroid": 4, "soybean": 10}
SENSITIVITY_METRIC = "manhattan"
NUM_LOCAL_GRID = [1, 2, 4]
MAX_NEIGHBOUR_GRID = {
    "glass":       [10, 25, 50],
    "hypothyroid": [25, 100, 250],
    "soybean":     [10, 50, 100],
}
SEEDS = [0, 1, 2, 3, 4]


def build_grid(dataset):
    grid = [{"n_clusters": k, "metric": metric, "num_local": NUM_LOCAL, "max_neighbour": MAX_NEIGHBOUR[dataset]}
            for metric in METRICS for k in K_GRID[dataset]]
    grid += [{"n_clusters": SENSITIVITY_K[dataset], "metric": SENSITIVITY_METRIC, "num_local": nl, "max_neighbour": mn}
             for nl in NUM_LOCAL_GRID for mn in MAX_NEIGHBOUR_GRID[dataset]]
    return unique(grid)


def plot_sweep(dataset):
    summary, runs = load_results("clarans", dataset)
    add_json_columns(summary, "params_json", ["n_clusters", "metric", "num_local", "max_neighbour"])
    add_json_columns(runs, "extra_json", ["final_cost"])
    stats = runs.groupby("config_id").agg(cost_mean=("final_cost", "mean")).reset_index()
    summary = summary.merge(stats, on="config_id", how="left")
    plot_dir = results_dir("clarans", dataset) / "plots"

    main = summary[(summary["num_local"] == NUM_LOCAL) & (summary["max_neighbour"] == MAX_NEIGHBOUR[dataset])]
    for value, fname, title in [
        ("cost_mean",           "cost_vs_k.png",           "Total Medoid Cost vs K"),
        ("silhouette_mean",     "silhouette_vs_k.png",     "Silhouette vs K (higher is better)"),
        ("davies_bouldin_mean", "davies_bouldin_vs_k.png", "Davies-Bouldin vs K (lower is better)"),
        ("ari_mean",            "ari_vs_k.png",            "ARI vs K (post-hoc, uses y_true)"),
        ("runtime_sec_mean",    "runtime_vs_k.png",        "Runtime (s) vs K"),
    ]:
        wide = main.pivot_table(index="n_clusters", columns="metric", values=value).reset_index()
        plot_metric_curve(wide, "n_clusters", METRICS, f"CLARANS - {dataset}: {title}",
                          plot_dir / fname, x_label="K (n_clusters)")

    k = SENSITIVITY_K[dataset]
    sens = summary[(summary["n_clusters"] == k) & (summary["metric"] == SENSITIVITY_METRIC)]
    for value, fname, label in [
        ("cost_mean",        "sensitivity_cost_heatmap.png",    "Mean Final Cost"),
        ("silhouette_mean",  "sensitivity_sil_heatmap.png",     "Mean Silhouette"),
        ("runtime_sec_mean", "sensitivity_runtime_heatmap.png", "Mean Runtime (s)"),
    ]:
        plot_param_heatmap(sens, "num_local", "max_neighbour", value,
                           f"CLARANS - {dataset} (K={k}, {SENSITIVITY_METRIC}): {label}", plot_dir / fname)

    print(f"\n  Best K per metric on {dataset} (by silhouette):")
    print(f"  {'metric':<14}{'best K':>8}{'silhouette':>12}{'DBI':>10}{'ARI':>10}{'runtime(s)':>12}")
    for metric in METRICS:
        sub = main[main["metric"] == metric]
        best = sub.loc[sub["silhouette_mean"].idxmax()]
        print(f"  {metric:<14}{best['n_clusters']:>8}{best['silhouette_mean']:>12.4f}"
              f"{best['davies_bouldin_mean']:>10.4f}{best['ari_mean']:>10.4f}{best['runtime_sec_mean']:>12.4f}")


if __name__ == "__main__":
    run_sweeps("clarans", CLARANS, build_grid, SEEDS, after=plot_sweep)
