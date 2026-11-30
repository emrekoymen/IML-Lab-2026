"""
CLARANS experiment sweep (Task 6).

Runs for each dataset (glass, hypothyroid, soybean):
  1. Main sweep: K x metric (euclidean, manhattan, cosine) at baseline
     (num_local=2, max_neighbour=25), 5 seeds per config (mean +/- std).
  2. Sensitivity sweep: num_local x max_neighbour at representative K values
     (manhattan metric), 5 seeds per config, all logged in the same suite.
  3. Post-sweep plots saved under results/clarans/<dataset>/plots/:
     - cost_vs_k.png, silhouette_vs_k.png, davies_bouldin_vs_k.png,
       ari_vs_k.png, runtime_vs_k.png
     - sensitivity_cost_heatmap.png, sensitivity_sil_heatmap.png,
       sensitivity_runtime_heatmap.png
  4. Console summary of best K per metric (internal criteria) and parameter sensitivity.

Outputs -> results/clarans/<dataset>/runs.csv
           results/clarans/<dataset>/summary.csv
           results/clarans/<dataset>/best_labels.npy
           results/clarans/<dataset>/plots/
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from algorithms.clarans import CLARANS
from core.plotting import plot_metric_curve, plot_param_heatmap
from core.preprocessing import load_preprocessed
from core.runner import run_experiment_suite

DATASETS = ["glass", "hypothyroid", "soybean"]
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "clarans"

# ---------------------------------------------------------------------------
# Parameter grids
# ---------------------------------------------------------------------------

K_GRID = {
    "glass":       [2, 3, 4, 5, 6, 7, 8, 9, 10],
    "hypothyroid": [2, 3, 4, 5, 6, 7, 8],
    "soybean":     [2, 4, 6, 8, 10, 12, 15, 19, 22],
}
METRICS = ["euclidean", "manhattan", "cosine"]
BASE_NUM_LOCAL = 2
# Dataset-scaled max_neighbour (Ng & Han 1994 recommend max(250, 0.0125*k*(n-k)))
BASE_MAX_NEIGHBOUR = {
    "glass":       25,
    "hypothyroid": 100,
    "soybean":     50,
}

# Sensitivity grid (num_local x max_neighbour) at representative K
SENSITIVITY_K = {
    "glass":       6,
    "hypothyroid": 4,
    "soybean":     10,
}
NUM_LOCAL_GRID = [1, 2, 4]
MAX_NEIGHBOUR_GRID = {
    "glass":       [10, 25, 50],
    "hypothyroid": [25, 100, 250],
    "soybean":     [10, 50, 100],
}
SENSITIVITY_METRIC = "manhattan"

SEEDS = [0, 1, 2, 3, 4]


def build_grid(dataset: str) -> list[dict]:
    seen = set()
    grid: list[dict] = []

    def _add(cfg: dict) -> None:
        key = json.dumps(cfg, sort_keys=True)
        if key not in seen:
            seen.add(key)
            grid.append(cfg)

    base_mn = BASE_MAX_NEIGHBOUR[dataset]

    # 1. Main K x metric sweep
    for metric in METRICS:
        for k in K_GRID[dataset]:
            _add({
                "n_clusters": k,
                "metric": metric,
                "num_local": BASE_NUM_LOCAL,
                "max_neighbour": base_mn,
            })

    # 2. num_local x max_neighbour sensitivity sweep
    k_sens = SENSITIVITY_K[dataset]
    for nl in NUM_LOCAL_GRID:
        for mn in MAX_NEIGHBOUR_GRID[dataset]:
            _add({
                "n_clusters": k_sens,
                "metric": SENSITIVITY_METRIC,
                "num_local": nl,
                "max_neighbour": mn,
            })

    return grid


def make_model(params: dict, seed: int | None) -> CLARANS:
    return CLARANS(**params, random_state=seed)


# ---------------------------------------------------------------------------
# Helpers & plotting
# ---------------------------------------------------------------------------

def _plot_dir(dataset: str) -> Path:
    d = RESULTS_DIR / dataset / "plots"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_tables(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(RESULTS_DIR / dataset / "summary.csv")
    summary["params"] = summary["params_json"].map(json.loads)
    summary["k"] = summary["params"].map(lambda p: p["n_clusters"])
    summary["metric"] = summary["params"].map(lambda p: p["metric"])
    summary["num_local"] = summary["params"].map(lambda p: p["num_local"])
    summary["max_neighbour"] = summary["params"].map(lambda p: p["max_neighbour"])

    runs = pd.read_csv(RESULTS_DIR / dataset / "runs.csv")
    extra = runs["extra_json"].map(json.loads)
    runs["final_cost"] = extra.map(lambda e: e["final_cost"])
    runs["n_swaps"] = extra.map(lambda e: e["n_swaps"])
    runs["n_evaluations"] = extra.map(lambda e: e["n_evaluations"])

    extra_stats = (
        runs.groupby("config_id")
        .agg(
            cost_mean=("final_cost", "mean"),
            cost_std=("final_cost", "std"),
            swaps_mean=("n_swaps", "mean"),
            evals_mean=("n_evaluations", "mean"),
        )
        .reset_index()
    )
    summary = summary.merge(extra_stats, on="config_id", how="left")
    return summary, runs


def plot_sweep_results(dataset: str) -> None:
    summary, _ = _load_tables(dataset)
    plot_dir = _plot_dir(dataset)

    # --- 1. Main K x metric curves (baseline num_local & max_neighbour) ---
    base_mn = BASE_MAX_NEIGHBOUR[dataset]
    main_df = summary[
        (summary["num_local"] == BASE_NUM_LOCAL) &
        (summary["max_neighbour"] == base_mn)
    ]
    metrics_present = [m for m in METRICS if m in main_df["metric"].unique()]

    curves = [
        ("cost_mean",           "cost_vs_k.png",           "Total Medoid Cost vs K"),
        ("silhouette_mean",     "silhouette_vs_k.png",     "Silhouette vs K (higher is better)"),
        ("davies_bouldin_mean", "davies_bouldin_vs_k.png", "Davies-Bouldin vs K (lower is better)"),
        ("ari_mean",            "ari_vs_k.png",            "ARI vs K (post-hoc, uses y_true)"),
        ("runtime_sec_mean",    "runtime_vs_k.png",        "Runtime (s) vs K"),
    ]
    for col, fname, title in curves:
        wide = main_df.pivot_table(index="k", columns="metric", values=col).reset_index()
        plot_metric_curve(
            df=wide,
            x_col="k",
            y_cols=[m for m in metrics_present if m in wide.columns],
            title=f"CLARANS — {dataset}: {title}",
            save_path=plot_dir / fname,
            x_label="K (n_clusters)",
        )

    # --- 2. num_local x max_neighbour sensitivity heatmaps ---
    k_sens = SENSITIVITY_K[dataset]
    sens_df = summary[
        (summary["k"] == k_sens) &
        (summary["metric"] == SENSITIVITY_METRIC)
    ]
    if not sens_df.empty:
        for col, fname, label in [
            ("cost_mean",        "sensitivity_cost_heatmap.png",    "Mean Final Cost"),
            ("silhouette_mean",  "sensitivity_sil_heatmap.png",     "Mean Silhouette"),
            ("runtime_sec_mean", "sensitivity_runtime_heatmap.png", "Mean Runtime (s)"),
        ]:
            plot_param_heatmap(
                df=sens_df,
                row_col="num_local",
                col_col="max_neighbour",
                value_col=col,
                title=f"CLARANS — {dataset} (K={k_sens}, {SENSITIVITY_METRIC}): {label}",
                save_path=plot_dir / fname,
            )

    # --- 3. Console summary ---
    print(f"\n  Best K per metric on {dataset} (internal Silhouette criterion):")
    print(f"  {'metric':<14}{'best K':>8}{'silhouette':>12}{'DBI':>10}{'ARI':>10}{'runtime(s)':>12}")
    for m in metrics_present:
        sub = main_df[main_df["metric"] == m]
        best = sub.loc[sub["silhouette_mean"].idxmax()]
        print(
            f"  {m:<14}{int(best['k']):>8}{best['silhouette_mean']:>12.4f}"
            f"{best['davies_bouldin_mean']:>10.4f}{best['ari_mean']:>10.4f}"
            f"{best['runtime_sec_mean']:>12.4f}"
        )
    print(f"  [plots] Sweep plots saved for {dataset}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    datasets = sys.argv[1:] or DATASETS
    for dataset in datasets:
        print(f"\n{'=' * 60}")
        print(f"CLARANS — {dataset}")
        print(f"{'=' * 60}")

        X, y_true, meta = load_preprocessed(dataset)
        print(f"  Shape: {X.shape}  |  Classes: {meta['n_classes']}")

        grid = build_grid(dataset)
        print(f"\n[Stage 1] Running sweep: {len(grid)} configurations x {len(SEEDS)} seeds...")
        run_experiment_suite(
            algo_name="clarans",
            factory_fn=make_model,
            dataset_name=dataset,
            param_grid=grid,
            seeds=SEEDS,
        )

        print("\n[Stage 2] Generating plots...")
        plot_sweep_results(dataset)

    print("\nDone. Results in results/clarans/")
