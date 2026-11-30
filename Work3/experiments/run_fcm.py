"""
Fuzzy C-Means (FCM) experiment sweep (Task 7 — Bezdek 1981).

Runs for each dataset (glass, hypothyroid, soybean):
  1. Main C x m sweep at baseline (init="random_centers", stop_criterion="centers",
     tol=1e-4), 5 seeds per config (mean +/- std).
  2. Ablation on initialization (random_centers, random_u, kmeans++), stopping
     criterion (centers, membership, objective), and tolerance (1e-2, 1e-4, 1e-6)
     at a representative C and m=2.0.
  3. Post-sweep plots saved under results/fcm/<dataset>/plots/:
     - objective_vs_c.png, silhouette_vs_c.png, davies_bouldin_vs_c.png, ari_vs_c.png
     - pc_vs_c.png (Partition Coefficient), pe_vs_c.png (Partition Entropy),
       xb_vs_c.png (Xie-Beni index)
     - c_m_sil_heatmap.png, c_m_pe_heatmap.png
     - init_comparison_iter.png
  4. Console summary of optimal C per m (Silhouette, Xie-Beni, Partition Coefficient)
     and init / stopping-criterion comparison.

Outputs -> results/fcm/<dataset>/runs.csv
           results/fcm/<dataset>/summary.csv
           results/fcm/<dataset>/best_labels.npy
           results/fcm/<dataset>/plots/
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from algorithms.fcm import FuzzyCMeans
from core.plotting import plot_bar, plot_metric_curve, plot_param_heatmap
from core.preprocessing import load_preprocessed
from core.runner import run_experiment_suite

DATASETS = ["glass", "hypothyroid", "soybean"]
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "fcm"

# ---------------------------------------------------------------------------
# Parameter grids
# ---------------------------------------------------------------------------

C_GRID = {
    "glass":       [2, 3, 4, 5, 6, 7, 8, 9, 10],
    "hypothyroid": [2, 3, 4, 5, 6, 7, 8],
    "soybean":     [2, 4, 6, 8, 10, 12, 15, 19, 22],
}
M_GRID = [1.2, 1.5, 2.0, 2.5, 3.0]

BASE_INIT = "random_centers"
BASE_STOP = "centers"
BASE_TOL = 1e-4
MAX_ITER = 300

ABLATION_C = {
    "glass":       6,
    "hypothyroid": 4,
    "soybean":     10,
}
# Use m=2.0 on low-dim glass; m=1.2 on high-dim hypothyroid/soybean to avoid
# uniform-membership collapse during init & stopping-criterion ablations.
ABLATION_M = {
    "glass":       2.0,
    "hypothyroid": 1.2,
    "soybean":     1.2,
}
INITS = ["random_centers", "random_u", "kmeans++"]
STOPS = ["centers", "membership", "objective"]
TOLS = [1e-2, 1e-4, 1e-6]

SEEDS = [0, 1, 2, 3, 4]


def build_grid(dataset: str) -> list[dict]:
    seen = set()
    grid: list[dict] = []

    def _add(cfg: dict) -> None:
        key = json.dumps(cfg, sort_keys=True)
        if key not in seen:
            seen.add(key)
            grid.append(cfg)

    # 1. Main C x m sweep
    for m in M_GRID:
        for c in C_GRID[dataset]:
            _add({
                "n_clusters": c,
                "m": m,
                "init": BASE_INIT,
                "stop_criterion": BASE_STOP,
                "tol": BASE_TOL,
                "max_iter": MAX_ITER,
            })

    # 2. Initialization & stopping-criterion ablation
    c_abl = ABLATION_C[dataset]
    m_abl = ABLATION_M[dataset]
    for init in INITS:
        for stop in STOPS:
            _add({
                "n_clusters": c_abl,
                "m": m_abl,
                "init": init,
                "stop_criterion": stop,
                "tol": BASE_TOL,
                "max_iter": MAX_ITER,
            })

    # 3. Tolerance ablation
    for tol in TOLS:
        _add({
            "n_clusters": c_abl,
            "m": m_abl,
            "init": BASE_INIT,
            "stop_criterion": BASE_STOP,
            "tol": tol,
            "max_iter": MAX_ITER,
        })

    return grid


def make_model(params: dict, seed: int | None) -> FuzzyCMeans:
    return FuzzyCMeans(**params, random_state=seed)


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
    summary["c"] = summary["params"].map(lambda p: p["n_clusters"])
    summary["m"] = summary["params"].map(lambda p: p["m"])
    summary["init"] = summary["params"].map(lambda p: p["init"])
    summary["stop_criterion"] = summary["params"].map(lambda p: p["stop_criterion"])
    summary["tol"] = summary["params"].map(lambda p: p["tol"])

    runs = pd.read_csv(RESULTS_DIR / dataset / "runs.csv")
    extra = runs["extra_json"].map(json.loads)
    runs["objective"] = extra.map(lambda e: e["objective"])
    runs["n_iter"] = extra.map(lambda e: e["n_iter"])
    runs["pc"] = extra.map(lambda e: e["partition_coefficient"])
    runs["pe"] = extra.map(lambda e: e["partition_entropy"])
    runs["xb"] = extra.map(lambda e: e["xie_beni"] if e["xie_beni"] is not None else np.nan)

    extra_stats = (
        runs.groupby("config_id")
        .agg(
            objective_mean=("objective", "mean"),
            objective_std=("objective", "std"),
            n_iter_mean=("n_iter", "mean"),
            pc_mean=("pc", "mean"),
            pe_mean=("pe", "mean"),
            xb_mean=("xb", "mean"),
        )
        .reset_index()
    )
    summary = summary.merge(extra_stats, on="config_id", how="left")
    return summary, runs


def plot_sweep_results(dataset: str) -> None:
    summary, _ = _load_tables(dataset)
    plot_dir = _plot_dir(dataset)

    # --- 1. Main C x m curves ---
    main_df = summary[
        (summary["init"] == BASE_INIT) &
        (summary["stop_criterion"] == BASE_STOP) &
        (summary["tol"] == BASE_TOL)
    ].copy()
    main_df["m_label"] = main_df["m"].map(lambda v: f"m={v}")
    m_labels = [f"m={v}" for v in M_GRID if f"m={v}" in main_df["m_label"].unique()]

    curves = [
        ("objective_mean",      "objective_vs_c.png",      "Fuzzy Objective J_m vs C"),
        ("silhouette_mean",     "silhouette_vs_c.png",     "Silhouette vs C (higher is better)"),
        ("davies_bouldin_mean", "davies_bouldin_vs_c.png", "Davies-Bouldin vs C (lower is better)"),
        ("ari_mean",            "ari_vs_c.png",            "ARI vs C (post-hoc, uses y_true)"),
        ("pc_mean",             "pc_vs_c.png",             "Partition Coefficient vs C (higher = crisper)"),
        ("pe_mean",             "pe_vs_c.png",             "Partition Entropy vs C (lower = crisper)"),
    ]
    for col, fname, title in curves:
        wide = main_df.pivot_table(index="c", columns="m_label", values=col).reset_index()
        plot_metric_curve(
            df=wide,
            x_col="c",
            y_cols=[ml for ml in m_labels if ml in wide.columns],
            title=f"FCM — {dataset}: {title}",
            save_path=plot_dir / fname,
            x_label="C (n_clusters)",
        )

    # Xie-Beni plot (drop extreme collapsed-center outliers > 1e4 for readability)
    xb_df = main_df[main_df["xb_mean"].notna() & (main_df["xb_mean"] < 1e4)]
    if not xb_df.empty:
        wide_xb = xb_df.pivot_table(index="c", columns="m_label", values="xb_mean").reset_index()
        cols_xb = [ml for ml in m_labels if ml in wide_xb.columns]
        if cols_xb:
            plot_metric_curve(
                df=wide_xb,
                x_col="c",
                y_cols=cols_xb,
                title=f"FCM — {dataset}: Xie-Beni Index vs C (lower is better)",
                save_path=plot_dir / "xb_vs_c.png",
                x_label="C (n_clusters)",
            )

    # --- 2. C x m heatmaps ---
    for col, fname, label in [
        ("silhouette_mean", "c_m_sil_heatmap.png", "Mean Silhouette"),
        ("pe_mean",         "c_m_pe_heatmap.png",  "Mean Partition Entropy"),
    ]:
        plot_param_heatmap(
            df=main_df,
            row_col="m",
            col_col="c",
            value_col=col,
            title=f"FCM — {dataset}: {label} (m vs C)",
            save_path=plot_dir / fname,
        )

    # --- 3. Initialization & stopping-criterion comparison ---
    c_abl = ABLATION_C[dataset]
    m_abl = ABLATION_M[dataset]
    abl_df = summary[
        (summary["c"] == c_abl) &
        (summary["m"] == m_abl) &
        (summary["tol"] == BASE_TOL)
    ].copy()
    if not abl_df.empty:
        abl_df["label"] = abl_df["init"] + " / " + abl_df["stop_criterion"]
        abl_df = abl_df.sort_values("label")
        plot_bar(
            labels=abl_df["label"].tolist(),
            values=abl_df["n_iter_mean"].tolist(),
            title=f"FCM — {dataset} (C={c_abl}, m={m_abl}): Iterations by Init & Stopping Criterion",
            xlabel="Init / Stopping Criterion",
            ylabel="Mean Iterations to Converge",
            save_path=plot_dir / "init_stop_iterations.png",
        )

    # --- 4. Console summary ---
    print(f"\n  Best C per fuzzifier m on {dataset} (internal Silhouette criterion):")
    print(f"  {'m':>6}{'best C':>8}{'silhouette':>12}{'PC':>8}{'PE':>8}{'XB':>10}{'ARI':>10}")
    for m_val in M_GRID:
        sub = main_df[main_df["m"] == m_val]
        if sub["silhouette_mean"].notna().any():
            best = sub.loc[sub["silhouette_mean"].idxmax()]
            if pd.isna(best["xb_mean"]):
                xb_str = "nan"
            elif best["xb_mean"] > 1e4:
                xb_str = f"{best['xb_mean']:.2e}"
            else:
                xb_str = f"{best['xb_mean']:.3f}"
            print(
                f"  {m_val:>6.1f}{int(best['c']):>8}{best['silhouette_mean']:>12.4f}"
                f"{best['pc_mean']:>8.3f}{best['pe_mean']:>8.3f}{xb_str:>10}{best['ari_mean']:>10.4f}"
            )

    if not abl_df.empty:
        print(f"\n  Init / Stopping Criterion ablation (C={c_abl}, m={m_abl}, tol={BASE_TOL}):")
        cols = ["init", "stop_criterion", "n_iter_mean", "objective_mean", "silhouette_mean", "ari_mean"]
        print(abl_df[cols].round(4).to_string(index=False))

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
        print(f"FUZZY C-MEANS — {dataset}")
        print(f"{'=' * 60}")

        X, y_true, meta = load_preprocessed(dataset)
        print(f"  Shape: {X.shape}  |  Classes: {meta['n_classes']}")

        grid = build_grid(dataset)
        print(f"\n[Stage 1] Running sweep: {len(grid)} configurations x {len(SEEDS)} seeds...")
        run_experiment_suite(
            algo_name="fcm",
            factory_fn=make_model,
            dataset_name=dataset,
            param_grid=grid,
            seeds=SEEDS,
        )

        print("\n[Stage 2] Generating plots...")
        plot_sweep_results(dataset)

    print("\nDone. Results in results/fcm/")
