"""
Improved K-Means (G-Means) experiment sweep .

Runs for each dataset (glass, hypothyroid, soybean):
  1. alpha × k_max × min_split_size sweep (k_init = 1) + a small k_init = 2 sweep,
     via the shared runner, 5 seeds per config
  2. Post-sweep plots: K found vs alpha, silhouette / ARI vs alpha,
     K-estimation history (K after every split round) for the best config
  3. Comparison IKM vs baseline K-Means (reads results/kmeans/<dataset>/summary.csv,
     so run experiments/run_kmeans.py first)

Outputs → results/ikmeans/<dataset>/runs.csv
           results/ikmeans/<dataset>/summary.csv
           results/ikmeans/<dataset>/best_labels.npy
           results/ikmeans/<dataset>/ikm_vs_kmeans.csv
           results/ikmeans/<dataset>/plots/

Notes
-----
- With k_init = 1 G-Means is deterministic (PCA-based split), so std over seeds is 0;
  seeds still matter for k_init > 1 (k-means++ seeding). TEAM_GUIDE rule 5 is respected.
- alpha: smaller -> harder to reject Gaussianity -> fewer splits. Paper default 0.0001.
- On one-hot encoded data (hypothyroid, soybean) projections are almost never Gaussian,
  so G-Means keeps splitting until k_max: k_max then acts as the real stopping rule.
  This is a known limitation of G-Means and is discussed in the report.
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from algorithms.ikmeans import GMeans
from core.preprocessing import load_preprocessed
from core.runner import run_experiment_suite
from core.plotting import plot_metric_curve

DATASETS = ["glass", "hypothyroid", "soybean"]
RESULTS_ROOT = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR = RESULTS_ROOT / "ikmeans"

# ---------------------------------------------------------------------------
# Parameter grids
# ---------------------------------------------------------------------------

ALPHAS = [0.0001, 0.001, 0.01, 0.05]
K_MAX_GRID = {
    "glass":       [10, 20],
    "hypothyroid": [10, 20, 30],
    "soybean":     [20, 30, 40],
}
MIN_SPLIT_SIZES = [25, 50]
SEEDS = [0, 1, 2, 3, 4]


def build_grid(dataset: str) -> list[dict]:
    grid = [
        {"alpha": a, "k_init": 1, "k_max": km, "min_split_size": ms}
        for a in ALPHAS
        for km in K_MAX_GRID[dataset]
        for ms in MIN_SPLIT_SIZES
    ]
    # small stochastic variant: start from 2 k-means++ centres instead of the global mean
    km_default = K_MAX_GRID[dataset][-1]
    grid += [
        {"alpha": a, "k_init": 2, "k_max": km_default, "min_split_size": 25}
        for a in ALPHAS
    ]
    return grid


def make_model(params: dict, seed) -> GMeans:
    return GMeans(**params, random_state=seed)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _plot_dir(dataset: str) -> Path:
    d = RESULTS_DIR / dataset / "plots"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_tables(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(RESULTS_DIR / dataset / "summary.csv")
    summary["params"] = summary["params_json"].map(json.loads)
    for key in ["alpha", "k_init", "k_max", "min_split_size"]:
        summary[key] = summary["params"].map(lambda p, k=key: p[k])

    runs = pd.read_csv(RESULTS_DIR / dataset / "runs.csv")
    extra = runs["extra_json"].map(json.loads)
    runs["k_found"] = extra.map(lambda e: e["k_found"])
    runs["hit_k_max"] = extra.map(lambda e: e["hit_k_max"])
    runs["k_history"] = extra.map(lambda e: e["k_history"])
    stats = (runs.groupby("config_id")
                 .agg(k_found_mean=("k_found", "mean"), k_found_std=("k_found", "std"),
                      hit_k_max_rate=("hit_k_max", "mean"))
                 .reset_index())
    return summary.merge(stats, on="config_id", how="left"), runs


# ---------------------------------------------------------------------------
# Post-sweep plots + console summary
# ---------------------------------------------------------------------------

def plot_sweep_results(dataset: str) -> None:
    summary, runs = _load_tables(dataset)
    plot_dir = _plot_dir(dataset)

    # 1-3: effect of alpha (k_init = 1, min_split_size = 25), one line per k_max
    base = summary[(summary["k_init"] == 1) & (summary["min_split_size"] == 25)]
    for value, fname, title in [
        ("k_found_mean",    "k_found_vs_alpha.png",    "K found vs alpha"),
        ("silhouette_mean", "silhouette_vs_alpha.png", "Silhouette vs alpha"),
        ("ari_mean",        "ari_vs_alpha.png",        "ARI vs alpha (post-hoc)"),
    ]:
        wide = base.pivot_table(index="alpha", columns="k_max", values=value)
        wide.columns = [f"k_max={c}" for c in wide.columns]
        wide = wide.reset_index()
        wide["alpha_label"] = wide["alpha"].map(lambda a: f"{a:g}")
        plot_metric_curve(
            df=wide, x_col="alpha_label", y_cols=[c for c in wide.columns if c.startswith("k_max=")],
            title=f"G-Means — {dataset}: {title}",
            save_path=plot_dir / fname, x_label="alpha (Anderson-Darling significance level)",
        )

    # 4: K estimation history of the best config (seed 0)
    best = summary[summary["is_best"]].iloc[0]
    hist = runs[(runs["config_id"] == best["config_id"])].iloc[0]["k_history"]
    hist_df = pd.DataFrame({"round": range(len(hist)), "K": hist})
    plot_metric_curve(
        df=hist_df, x_col="round", y_cols=["K"],
        title=f"G-Means — {dataset}: K after each split round (best config)",
        save_path=plot_dir / "k_history_best.png", x_label="split round",
    )

    # Console summary
    cols = ["alpha", "k_init", "k_max", "min_split_size", "k_found_mean", "hit_k_max_rate",
            "silhouette_mean", "davies_bouldin_mean", "ari_mean", "runtime_sec_mean"]
    print(f"\n  G-Means results for {dataset} (k_init=1, min_split_size=25):")
    print(base.sort_values(["k_max", "alpha"])[cols].round(4).to_string(index=False))
    print(f"\n  Best config (selected by silhouette, no y_true): {best['params_json']}  "
          f"-> K={int(round(best['n_clusters_found_mean']))}, "
          f"silhouette={best['silhouette_mean']:.3f}, ari={best['ari_mean']:.3f}")
    print(f"  [plots] Sweep plots saved for {dataset}")


def compare_with_kmeans(dataset: str) -> None:
    """IKM vs baseline K-Means at the same K and vs the best K-Means config."""
    km_path = RESULTS_ROOT / "kmeans" / dataset / "summary.csv"
    if not km_path.exists():
        print("  (run experiments/run_kmeans.py first to get the IKM vs K-Means comparison)")
        return
    km = pd.read_csv(km_path)
    km["params"] = km["params_json"].map(json.loads)
    km["k"] = km["params"].map(lambda p: p["n_clusters"])
    km_base = km[km["params"].map(lambda p: p["init"] == "random" and p["metric"] == "sqeuclidean")]

    ikm, _ = _load_tables(dataset)
    best_ikm = ikm[ikm["is_best"]].iloc[0]
    k_ikm = int(round(best_ikm["n_clusters_found_mean"]))
    # baseline K-Means with the K closest to the one G-Means found
    same_k = km_base.iloc[(km_base["k"] - k_ikm).abs().argsort()[:1]].iloc[0]
    best_km = km[km["is_best"]].iloc[0]

    metrics = ["n_clusters_found_mean", "silhouette_mean", "davies_bouldin_mean",
               "ari_mean", "nmi_mean", "f1_macro_mean", "runtime_sec_mean"]
    table = pd.DataFrame({
        "G-Means (best)": best_ikm[metrics],
        f"K-Means random, K={int(same_k['k'])}": same_k[metrics],
        "K-Means (best config)": best_km[metrics],
    }).T.astype(float).round(4)
    table.to_csv(RESULTS_DIR / dataset / "ikm_vs_kmeans.csv")
    print(f"\n  IKM vs K-Means on {dataset}:\n{table.to_string()}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    datasets = sys.argv[1:] or DATASETS          # e.g. python experiments/run_ikmeans.py glass
    for dataset in datasets:
        print(f"\n{'='*60}")
        print(f"G-MEANS (IKM) — {dataset}")
        print(f"{'='*60}")

        X, y_true, meta = load_preprocessed(dataset)
        print(f"  Shape: {X.shape}  |  Classes: {meta['n_classes']}")

        grid = build_grid(dataset)
        print(f"\n[Stage 1] Running sweep: {len(grid)} configurations x {len(SEEDS)} seeds...")
        run_experiment_suite(
            algo_name="ikmeans",
            factory_fn=make_model,
            dataset_name=dataset,
            param_grid=grid,
            seeds=SEEDS,
        )

        print("\n[Stage 2] Generating plots...")
        plot_sweep_results(dataset)

        print("\n[Stage 3] Comparing with baseline K-Means...")
        compare_with_kmeans(dataset)

    print("\nDone. Results in results/ikmeans/")