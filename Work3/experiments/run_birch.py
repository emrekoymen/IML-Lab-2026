"""
BIRCH (Task 3). The main sweep is threshold x n_clusters with branching_factor=50. We also try
a few branching factors at a fixed threshold and cluster count. BIRCH is deterministic,
so there are no seeds.

Usage: python experiments/run_birch.py [dataset ...]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algorithms.birch_model import BIRCHModel
from core.plotting import plot_metric_curve, plot_param_heatmap
from core.runner import add_json_columns, load_results, results_dir, run_sweeps

# threshold is a radius in the scaled space, so it has to grow with the number of features
THRESHOLDS = {
    "glass":       [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
    "hypothyroid": [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0],
    "soybean":     [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0],
}
# None = keep the CF-tree subclusters, no global clustering step
N_CLUSTERS = [None, 2, 3, 4, 5, 6, 8, 10, 15, 19, 20]
BRANCHING_FACTORS = [10, 25, 50, 100]
BF_SWEEP_THRESHOLDS = {"glass": 0.5, "hypothyroid": 1.5, "soybean": 2.0}
BF_SWEEP_N_CLUSTERS = 4


def build_grid(dataset):
    grid = [{"threshold": t, "branching_factor": 50, "n_clusters": k}
            for t in THRESHOLDS[dataset] for k in N_CLUSTERS]
    grid += [{"threshold": BF_SWEEP_THRESHOLDS[dataset], "branching_factor": bf, "n_clusters": BF_SWEEP_N_CLUSTERS}
             for bf in BRANCHING_FACTORS if bf != 50]  # bf=50 is already in the main grid
    return grid


def add_params(df):
    add_json_columns(df, "params_json", ["threshold", "branching_factor"])
    df["n_clusters_param"] = df["params_json"].map(lambda s: str(json.loads(s)["n_clusters"]))
    return df


def plot_sweep(dataset):
    summary, runs = load_results("birch", dataset)
    summary, runs = add_params(summary), add_params(runs)
    plot_dir = results_dir("birch", dataset) / "plots"

    main = summary[summary["branching_factor"] == 50]
    for metric in ["silhouette_mean", "ari_mean"]:
        plot_param_heatmap(main, "n_clusters_param", "threshold", metric, f"BIRCH - {dataset}",
                           plot_dir / f"thresh_nclusters_{metric}.png")

    bf = summary[(summary["threshold"] == BF_SWEEP_THRESHOLDS[dataset])
                 & (summary["n_clusters_param"] == str(BF_SWEEP_N_CLUSTERS))]
    if not bf.empty:
        plot_metric_curve(bf.sort_values("branching_factor"), "branching_factor",
                          ["silhouette_mean", "runtime_sec_mean"],
                          f"BIRCH branching_factor sensitivity - {dataset}",
                          plot_dir / "branching_factor_sensitivity.png")

    #number of CF-tree subclusters: shows where a large threshold collapses the tree
    add_json_columns(runs, "extra_json", ["n_subclusters"])
    runs = runs[runs["branching_factor"] == 50]
    plot_param_heatmap(runs, "n_clusters_param", "threshold",
                       "n_subclusters", f"BIRCH n_subclusters (CF-tree) - {dataset}",
                       plot_dir / "nsubclusters_heatmap.png")


if __name__ == "__main__":
    run_sweeps("birch", BIRCHModel, build_grid, after=plot_sweep)
