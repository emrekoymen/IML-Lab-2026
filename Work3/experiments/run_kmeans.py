"""
K-Means experiment sweep .

Runs for each dataset (glass, hypothyroid, soybean):
  1. Full K × metric × init sweep via the shared runner, 5 seeds per config (mean ± std)
  2. Post-sweep plots: elbow curve (SSE vs K), silhouette / Davies-Bouldin / ARI vs K,
     seed stability (std of SSE) for random vs k-means++ initialisation, iterations vs K
  3. Console summary: elbow K and best-silhouette K for every variant

Outputs → results/kmeans/<dataset>/runs.csv
           results/kmeans/<dataset>/summary.csv
           results/kmeans/<dataset>/best_labels.npy
           results/kmeans/<dataset>/plots/

Notes
-----
- K-Means is stochastic (random initial centroids) → SEEDS = [0, 1, 2, 3, 4] (TEAM_GUIDE rule 5).
- metric="sqeuclidean" is the required setting; metric="manhattan" is the optional second
  distance. With manhattan the mean-update step is NOT the L1 minimiser (the median is),
  see algorithms/kmeans.py for the discussion.
- K is chosen with internal criteria only (elbow on SSE + silhouette); y_true is never used
  for selection — ARI is plotted only for post-hoc discussion.
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from algorithms.kmeans import KMeans
from core.preprocessing import load_preprocessed
from core.runner import run_experiment_suite
from core.plotting import plot_metric_curve

DATASETS = ["glass", "hypothyroid", "soybean"]
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "kmeans"

# ---------------------------------------------------------------------------
# Parameter grids
# ---------------------------------------------------------------------------

# K values: around the number of true classes (glass 6, hypothyroid 4, soybean 19)
K_GRID = {
    "glass":       [2, 3, 4, 5, 6, 7, 8, 9, 10],
    "hypothyroid": [2, 3, 4, 5, 6, 7, 8, 9, 10],
    "soybean":     [2, 4, 6, 8, 10, 12, 15, 19, 22, 25],
}
METRICS = ["sqeuclidean", "manhattan"]     # required + optional second distance
INITS = ["random", "kmeans++"]             # basic K-Means vs careful seeding
SEEDS = [0, 1, 2, 3, 4]
MAX_ITER = 300
TOL = 1e-4


def build_grid(dataset: str) -> list[dict]:
    return [
        {"n_clusters": k, "init": init, "metric": metric, "max_iter": MAX_ITER, "tol": TOL}
        for metric in METRICS
        for init in INITS
        for k in K_GRID[dataset]
    ]


def make_model(params: dict, seed) -> KMeans:
    return KMeans(**params, random_state=seed)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _plot_dir(dataset: str) -> Path:
    d = RESULTS_DIR / dataset / "plots"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _variant(p: dict) -> str:
    return f"{p['init']} / {p['metric']}"


def elbow_k(ks: np.ndarray, sse: np.ndarray) -> int:
    """Elbow = point of the SSE curve with the largest distance to the straight line
    joining the first and the last point (a simple, reproducible 'knee' rule)."""
    ks = np.asarray(ks, dtype=float)
    sse = np.asarray(sse, dtype=float)
    # normalise both axes to [0, 1] so the distance is not dominated by SSE's scale
    x = (ks - ks.min()) / (ks.max() - ks.min())
    y = (sse - sse.min()) / (sse.max() - sse.min() + 1e-12)
    p1, p2 = np.array([x[0], y[0]]), np.array([x[-1], y[-1]])
    line = (p2 - p1) / np.linalg.norm(p2 - p1)
    pts = np.stack([x, y], axis=1) - p1
    dist = np.abs(pts[:, 0] * line[1] - pts[:, 1] * line[0])
    return int(ks[dist.argmax()])


def _load_tables(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """summary.csv (1 row per config) enriched with params, and per-config SSE stats
    computed from runs.csv (SSE is logged in extra_json by KMeans.extra_info_)."""
    summary = pd.read_csv(RESULTS_DIR / dataset / "summary.csv")
    summary["params"] = summary["params_json"].map(json.loads)
    summary["k"] = summary["params"].map(lambda p: p["n_clusters"])
    summary["variant"] = summary["params"].map(_variant)

    runs = pd.read_csv(RESULTS_DIR / dataset / "runs.csv")
    extra = runs["extra_json"].map(json.loads)
    runs["sse"] = extra.map(lambda e: e["sse"])
    runs["n_iter"] = extra.map(lambda e: e["n_iter"])
    sse_stats = (runs.groupby("config_id")
                     .agg(sse_mean=("sse", "mean"), sse_std=("sse", "std"),
                          n_iter_mean=("n_iter", "mean"))
                     .reset_index())
    summary = summary.merge(sse_stats, on="config_id", how="left")
    return summary, runs


def _wide(df: pd.DataFrame, value: str) -> pd.DataFrame:
    """k as rows, one column per variant — the format plot_metric_curve expects."""
    return df.pivot_table(index="k", columns="variant", values=value).reset_index()


# ---------------------------------------------------------------------------
# Post-sweep plots + console summary
# ---------------------------------------------------------------------------

def plot_sweep_results(dataset: str) -> None:
    summary, _ = _load_tables(dataset)
    plot_dir = _plot_dir(dataset)
    variants = sorted(summary["variant"].unique())

    curves = [
        ("sse_mean",             "elbow_sse.png",          "Elbow: SSE vs K (mean of 5 seeds)"),
        ("silhouette_mean",      "silhouette_vs_k.png",    "Silhouette vs K (higher is better)"),
        ("davies_bouldin_mean",  "davies_bouldin_vs_k.png", "Davies-Bouldin vs K (lower is better)"),
        ("ari_mean",             "ari_vs_k.png",           "ARI vs K (post-hoc, uses y_true)"),
        ("sse_std",              "sse_std_vs_k.png",       "Seed stability: std of SSE vs K"),
        ("n_iter_mean",          "iterations_vs_k.png",    "Iterations to converge vs K"),
        ("runtime_sec_mean",     "runtime_vs_k.png",       "Runtime (s) vs K"),
    ]
    for value, fname, title in curves:
        wide = _wide(summary, value)
        plot_metric_curve(
            df=wide, x_col="k", y_cols=[v for v in variants if v in wide.columns],
            title=f"K-Means — {dataset}: {title}",
            save_path=plot_dir / fname, x_label="K (n_clusters)",
        )

    # Console summary: how K would be chosen with internal criteria only
    print(f"\n  K selection for {dataset} (internal criteria only):")
    print(f"  {'variant':<26}{'elbow K':>8}{'best-silhouette K':>19}{'silhouette':>12}")
    for v in variants:
        sub = summary[summary["variant"] == v].sort_values("k")
        k_elbow = elbow_k(sub["k"].to_numpy(), sub["sse_mean"].to_numpy())
        best = sub.loc[sub["silhouette_mean"].idxmax()]
        print(f"  {v:<26}{k_elbow:>8}{int(best['k']):>19}{best['silhouette_mean']:>12.3f}")

    # Random vs k-means++ at the same K (squared Euclidean): quality and stability
    sq = summary[summary["params"].map(lambda p: p["metric"]) == "sqeuclidean"]
    cmp = sq.pivot_table(index="k", columns="variant",
                         values=["sse_mean", "sse_std", "ari_mean"]).round(3)
    print(f"\n  random vs k-means++ (sqeuclidean), mean over 5 seeds:\n{cmp.to_string()}")
    print(f"  [plots] Sweep plots saved for {dataset}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    datasets = sys.argv[1:] or DATASETS          # e.g. python experiments/run_kmeans.py glass
    for dataset in datasets:
        print(f"\n{'='*60}")
        print(f"K-MEANS — {dataset}")
        print(f"{'='*60}")

        X, y_true, meta = load_preprocessed(dataset)
        print(f"  Shape: {X.shape}  |  Classes: {meta['n_classes']}")

        grid = build_grid(dataset)
        print(f"\n[Stage 1] Running sweep: {len(grid)} configurations x {len(SEEDS)} seeds...")
        run_experiment_suite(
            algo_name="kmeans",
            factory_fn=make_model,
            dataset_name=dataset,
            param_grid=grid,
            seeds=SEEDS,
        )

        print("\n[Stage 2] Generating plots...")
        plot_sweep_results(dataset)

    print("\nDone. Results in results/kmeans/")