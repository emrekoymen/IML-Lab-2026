"""
DBSCAN (Task 2). Sweeps eps, min_samples and the metric, draws the k-distance plots we used to
pick the eps range, and compares the runtime of sklearn's nearest-neighbour backends.

Usage: python experiments/run_dbscan.py [dataset ...]
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.neighbors import NearestNeighbors

from algorithms.dbscan_model import DBSCANModel
from core.plotting import plot_bar, plot_dbscan_sensitivity, plot_k_distance, plot_param_heatmap
from core.preprocessing import load_preprocessed
from core.runner import add_json_columns, load_results, results_dir, run_sweeps

METRICS = ["euclidean", "manhattan", "cosine"]
#larger eps for more dimensions: glass 9, hypothyroid 51, soybean 99 features after encoding
EPS_GRIDS = {
    "glass":       [0.3, 0.5, 0.7, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0],
    "hypothyroid": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0],
    "soybean":     [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0],
}
# Cosine distances use a smaller numerical range than Euclidean or Manhattan distances.
EPS_GRIDS_COSINE = {
    "glass":       [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7],
    "hypothyroid": [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7],
    "soybean":     [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5],
}
MIN_SAMPLES = [3, 5, 10, 15, 20]
K_DISTANCE_K = 5
BENCHMARK_EPS = {"glass": 1.0, "hypothyroid": 2.5, "soybean": 5.0}


def build_grid(dataset):
    # algorithm="auto" lets sklearn use brute force for cosine
    grid = []
    for metric in METRICS:
        eps_values = EPS_GRIDS_COSINE[dataset] if metric == "cosine" else EPS_GRIDS[dataset]
        grid.extend({"eps": eps, "min_samples": ms, "metric": metric, "algorithm": "auto"}
                    for eps in eps_values for ms in MIN_SAMPLES)
    return grid


def plot_k_distances(dataset, X, plot_dir):
    k = K_DISTANCE_K
    for metric in ["euclidean", "manhattan"]:
        distances = NearestNeighbors(n_neighbors=k, metric=metric, n_jobs=-1).fit(X).kneighbors(X)[0]
        kth = distances[:, -1]
        plot_k_distance(kth, k, dataset, metric, plot_dir / f"kdist_k{k}_{metric}.png")
        print(f"  [k-dist] k={k} {metric}: median={np.median(kth):.3f}  90th={np.percentile(kth, 90):.3f}")


def benchmark_backends(dataset, X, plot_dir):
    """Times every nearest-neighbour backend at one middle eps. They all have to give the same
    labels, only the runtime should change.
    """
    eps = BENCHMARK_EPS[dataset]
    backends = [("auto", "auto", "euclidean"), ("ball_tree", "ball_tree", "euclidean"),
                ("kd_tree", "kd_tree", "euclidean"), ("brute", "brute", "euclidean"),
                ("brute+cosine", "brute", "cosine")]
    names, runtimes, reference = [], [], None
    for name, algorithm, metric in backends:
        start = time.perf_counter()
        labels = DBSCANModel(eps=eps, min_samples=5, metric=metric, algorithm=algorithm).fit_predict(X)
        runtime = time.perf_counter() - start
        names.append(name)
        runtimes.append(round(runtime, 4))
        if reference is None:
            reference = labels
        same = np.array_equal(labels, reference) if metric == "euclidean" else "-"
        print(f"  [bench] {name}: {runtime:.3f}s  same labels as auto: {same}")
    plot_bar(names, runtimes, f"DBSCAN algorithm runtime - {dataset} (eps={eps}, min_samples=5)",
             "algorithm", "Runtime (s)", plot_dir / "algorithm_runtime.png")


def plot_sweep(dataset, plot_dir):
    summary, _ = load_results("dbscan", dataset)
    add_json_columns(summary, "params_json", ["eps", "min_samples", "metric"])
    for metric in METRICS:
        sub = summary[summary["metric"] == metric]
        sensitivity = sub[sub["min_samples"] == 5].sort_values("eps")
        if not sensitivity.empty:
            plot_dbscan_sensitivity(sensitivity, "eps", f"DBSCAN sensitivity - {dataset} {metric} (min_samples=5)",
                                    plot_dir / f"{metric}_ms5_sensitivity.png")
        if sub["silhouette_mean"].notna().any():
            plot_param_heatmap(sub.rename(columns={"min_samples": "ms"}), "ms", "eps", "silhouette_mean",
                               f"DBSCAN Silhouette - {dataset} {metric}", plot_dir / f"{metric}_sil_heatmap.png")


def after_sweep(dataset):
    X = load_preprocessed(dataset)[0]
    plot_dir = results_dir("dbscan", dataset) / "plots"
    plot_k_distances(dataset, X, plot_dir)
    benchmark_backends(dataset, X, plot_dir)
    plot_sweep(dataset, plot_dir)


if __name__ == "__main__":
    run_sweeps("dbscan", DBSCANModel, build_grid, after=after_sweep)
