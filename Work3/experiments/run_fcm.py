"""
Fuzzy C-Means (Task 7). The main sweep is C x m (random centres, stop on centre shift, tol=1e-4).
At one C we also try the other initialisations, stopping criteria and tolerances. 5 seeds per config.

Usage: python experiments/run_fcm.py [dataset ...]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algorithms.fcm import FuzzyCMeans
from core.plotting import plot_bar, plot_metric_curve, plot_param_heatmap
from core.runner import add_json_columns, load_results, results_dir, run_sweeps, unique

C_GRID = {
    "glass":       [2, 3, 4, 5, 6, 7, 8, 9, 10],
    "hypothyroid": [2, 3, 4, 5, 6, 7, 8],
    "soybean":     [2, 4, 6, 8, 10, 12, 15, 19, 22],
}
M_GRID = [1.2, 1.5, 2.0, 2.5, 3.0]
BASE = {"init": "random_centers", "stop_criterion": "centers", "tol": 1e-4, "max_iter": 300}

ABLATION_C = {"glass": 6, "hypothyroid": 4, "soybean": 10}
# with many one-hot features m=2 gives almost uniform memberships, so the ablation uses m=1.2 there
ABLATION_M = {"glass": 2.0, "hypothyroid": 1.2, "soybean": 1.2}
INITS = ["random_centers", "random_u", "kmeans++"]
STOPS = ["centers", "membership", "objective"]
TOLS = [1e-2, 1e-4, 1e-6]
SEEDS = [0, 1, 2, 3, 4]


def build_grid(dataset):
    c, m = ABLATION_C[dataset], ABLATION_M[dataset]
    grid = [{**BASE, "n_clusters": c_, "m": m_} for m_ in M_GRID for c_ in C_GRID[dataset]]
    grid += [{**BASE, "n_clusters": c, "m": m, "init": init, "stop_criterion": stop}
             for init in INITS for stop in STOPS]
    grid += [{**BASE, "n_clusters": c, "m": m, "tol": tol} for tol in TOLS]
    return unique(grid)


def plot_sweep(dataset):
    summary, runs = load_results("fcm", dataset)
    add_json_columns(summary, "params_json", ["n_clusters", "m", "init", "stop_criterion", "tol"])
    add_json_columns(runs, "extra_json",
                     ["objective", "n_iter", "partition_coefficient", "partition_entropy", "xie_beni"])
    runs["xie_beni"] = runs["xie_beni"].astype(float)  # None when two centres coincide
    stats = runs.groupby("config_id").agg(
        objective_mean=("objective", "mean"), n_iter_mean=("n_iter", "mean"), pc_mean=("partition_coefficient", "mean"),
        pe_mean=("partition_entropy", "mean"), xb_mean=("xie_beni", "mean")).reset_index()
    summary = summary.merge(stats, on="config_id", how="left")
    plot_dir = results_dir("fcm", dataset) / "plots"

    main = summary[(summary["init"] == BASE["init"]) & (summary["stop_criterion"] == BASE["stop_criterion"])
                   & (summary["tol"] == BASE["tol"])].copy()
    main["m_label"] = "m=" + main["m"].astype(str)
    m_labels = [f"m={m}" for m in M_GRID]
    for value, fname, title in [
        ("objective_mean",      "objective_vs_c.png",      "Fuzzy Objective J_m vs C"),
        ("silhouette_mean",     "silhouette_vs_c.png",     "Silhouette vs C (higher is better)"),
        ("davies_bouldin_mean", "davies_bouldin_vs_c.png", "Davies-Bouldin vs C (lower is better)"),
        ("ari_mean",            "ari_vs_c.png",            "ARI vs C (post-hoc, uses y_true)"),
        ("pc_mean",             "pc_vs_c.png",             "Partition Coefficient vs C (higher = crisper)"),
        ("pe_mean",             "pe_vs_c.png",             "Partition Entropy vs C (lower = crisper)"),
    ]:
        wide = main.pivot_table(index="n_clusters", columns="m_label", values=value).reset_index()
        plot_metric_curve(wide, "n_clusters", [m for m in m_labels if m in wide.columns],
                          f"FCM - {dataset}: {title}", plot_dir / fname, x_label="C (n_clusters)")

    # Xie-Beni explodes (> 1e4) when two centres almost coincide, so those points are left out of the plot
    xb = main[main["xb_mean"] < 1e4].pivot_table(index="n_clusters", columns="m_label", values="xb_mean").reset_index()
    plot_metric_curve(xb, "n_clusters", [m for m in m_labels if m in xb.columns],
                      f"FCM - {dataset}: Xie-Beni Index vs C (lower is better)", plot_dir / "xb_vs_c.png",
                      x_label="C (n_clusters)")

    for value, fname, label in [("silhouette_mean", "c_m_sil_heatmap.png", "Mean Silhouette"),
                                ("pe_mean", "c_m_pe_heatmap.png", "Mean Partition Entropy")]:
        plot_param_heatmap(main.rename(columns={"n_clusters": "c"}), "m", "c", value,
                           f"FCM - {dataset}: {label} (m vs C)", plot_dir / fname)

    c, m = ABLATION_C[dataset], ABLATION_M[dataset]
    ablation = summary[(summary["n_clusters"] == c) & (summary["m"] == m) & (summary["tol"] == BASE["tol"])].copy()
    ablation["label"] = ablation["init"] + " / " + ablation["stop_criterion"]
    ablation = ablation.sort_values("label")
    plot_bar(ablation["label"].tolist(), ablation["n_iter_mean"].tolist(),
             f"FCM - {dataset} (C={c}, m={m}): Iterations by Init & Stopping Criterion",
             "Init / Stopping Criterion", "Mean Iterations to Converge", plot_dir / "init_stop_iterations.png")

    print(f"\n  Best C per fuzzifier m on {dataset} (by silhouette):")
    print(f"  {'m':>6}{'best C':>8}{'silhouette':>12}{'PC':>8}{'PE':>8}{'XB':>10}{'ARI':>10}")
    for m_value in M_GRID:
        sub = main[main["m"] == m_value]
        if sub["silhouette_mean"].isna().all():
            continue
        best = sub.loc[sub["silhouette_mean"].idxmax()]
        print(f"  {m_value:>6.1f}{best['n_clusters']:>8}{best['silhouette_mean']:>12.4f}{best['pc_mean']:>8.3f}"
              f"{best['pe_mean']:>8.3f}{best['xb_mean']:>10.3g}{best['ari_mean']:>10.4f}")

    print(f"\n  Init / stopping criterion ablation (C={c}, m={m}, tol={BASE['tol']}):")
    cols = ["init", "stop_criterion", "n_iter_mean", "objective_mean", "silhouette_mean", "ari_mean"]
    print(ablation[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    run_sweeps("fcm", FuzzyCMeans, build_grid, SEEDS, after=plot_sweep)
