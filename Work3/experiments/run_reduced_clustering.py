"""
Section 1.2, tasks 3-4: clustering after dimensionality reduction.

First we pick one of our own partitional algorithms (K-Means, G-Means or CLARANS) by comparing
their best configs (see SELECTION_CRITERION). Then we run it with the same hyperparameters and
seeds on the original data, on PCA keeping PCA_VARIANCE of the variance, on PCA 2D and on Isomap 2D.
Internal metrics are always computed in the original space so the four runs can be compared.
Finally we plot the clusters in PCA and Isomap space next to the true classes.

Needs the outputs of run_visualization.py and of the K-Means, G-Means and CLARANS sweeps.
Usage: python experiments/run_reduced_clustering.py
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

from algorithms.clarans import CLARANS
from algorithms.ikmeans import GMeans
from algorithms.kmeans import KMeans
from algorithms.pca import MyPCA
from core.metrics import build_confusion_matrix, evaluate_clustering
from core.plotting import plot_confusion_matrix, save
from core.preprocessing import load_preprocessed
from core.runner import DATASETS, RESULTS_DIR, measure, mean_std

CANDIDATES = {"kmeans": KMeans, "ikmeans": GMeans, "clarans": CLARANS}
SEEDS = [0, 1, 2, 3, 4]
PCA_VARIANCE = 0.90
PCA_KEY = f"pca_{int(PCA_VARIANCE * 100)}var"
OUT_DIR = RESULTS_DIR / "reduced"

SELECTION_CRITERION = (
    "Clustering quality = mean ARI of each algorithm's best (internally selected) config, "
    "averaged over the three datasets. ARI is used only to compare already-tuned algorithms, "
    "never to tune hyperparameters. Ties (<0.01) are broken by stability (lower mean ARI std)."
)


def select_algorithm():
    n_classes = {dataset: load_preprocessed(dataset)[2]["n_classes"] for dataset in DATASETS}
    rows = []
    for algo in CANDIDATES:
        for dataset in DATASETS:
            summary = pd.read_csv(RESULTS_DIR / algo / dataset / "summary.csv")
            best = summary[summary["is_best"]].iloc[0]
            rows.append({
                "algorithm": algo,
                "dataset": dataset,
                "params_json": best["params_json"],
                "k_found": best["n_clusters_found_mean"],
                "n_classes": n_classes[dataset],
                "silhouette": best["silhouette_mean"],
                "davies_bouldin": best["davies_bouldin_mean"],
                "ari": best["ari_mean"],
                "ari_std": 0.0 if pd.isna(best["ari_std"]) else best["ari_std"],
                "nmi": best["nmi_mean"],
                "f1_macro": best["f1_macro_mean"],
                "runtime_sec": best["runtime_sec_mean"],
            })
    detail = pd.DataFrame(rows)

    selection = (detail.assign(k_error=(detail["k_found"] - detail["n_classes"]).abs())
                 .groupby("algorithm", sort=False)
                 .agg(quality_mean_ari=("ari", "mean"),
                      quality_mean_nmi=("nmi", "mean"),
                      quality_mean_silhouette=("silhouette", "mean"),
                      efficiency_mean_runtime_sec=("runtime_sec", "mean"),
                      stability_mean_ari_std=("ari_std", "mean"),
                      interpretability_mean_abs_k_minus_classes=("k_error", "mean"))
                 .reset_index())
    #highest mean ARI. Among algorithms within 0.01 of it, the most stable one wins
    best_ari = selection["quality_mean_ari"].max()
    tied = selection[selection["quality_mean_ari"] >= best_ari - 0.01]
    chosen = tied.sort_values("stability_mean_ari_std").iloc[0]["algorithm"]
    selection["is_selected"] = selection["algorithm"] == chosen

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    detail.to_csv(OUT_DIR / "selection_detail.csv", index=False)
    selection.round(4).to_csv(OUT_DIR / "algorithm_selection.csv", index=False)
    return chosen, detail, selection.round(4)


def reduced_spaces(dataset, X):
    """Builds the input spaces we cluster on. Returns {variant: (data, reduction time in s,
    number of dimensions)} and the fitted PCA.
    """
    start = time.perf_counter()
    pca = MyPCA().fit(X)
    pca_time = time.perf_counter() - start
    k = pca.n_components_for_variance(PCA_VARIANCE)

    iso_dir = RESULTS_DIR / "isomap" / dataset
    sweep = pd.read_csv(iso_dir / "isomap_sweep.csv")
    iso_time = float(sweep.loc[sweep["is_selected"], "fit_time_sec"].iloc[0])
    spaces = {
        "original": (X, 0.0, X.shape[1]),
        PCA_KEY: (pca.transform(X, n_components=k), pca_time, k),
        "pca_2d": (pca.transform(X, n_components=2), pca_time, 2),
        "isomap_2d": (np.load(iso_dir / "X_isomap_2d.npy"), iso_time, 2),
    }
    return spaces, pca


def run_dataset(algo, dataset, params):
    X, y_true, _ = load_preprocessed(dataset)
    spaces, pca = reduced_spaces(dataset, X)

    rows, first_seed_labels, original_labels = [], {}, {}
    for variant, (Z, reduction_time, n_dims) in spaces.items():
        for seed in SEEDS:
            model = CANDIDATES[algo](**params, random_state=seed)
            labels, seconds, memory = measure(lambda: np.asarray(model.fit_predict(Z), dtype=int))
            if variant == "original":
                original_labels[seed] = labels
            if seed == SEEDS[0]:
                first_seed_labels[variant] = labels
            n_found = len(np.unique(labels[labels != -1]))
            rows.append({
                "dataset": dataset, "algorithm": algo, "variant": variant, "n_dims": n_dims, "seed": seed,
                **evaluate_clustering(X, labels, y_true),  #internal metrics in the original space
                "silhouette_reduced_space": float(silhouette_score(Z, labels)) if 1 < n_found < len(Z) else np.nan,
                "ari_vs_original": float(adjusted_rand_score(original_labels[seed], labels)),
                "cluster_time_sec": seconds, "reduction_time_sec": reduction_time,
                "total_time_sec": seconds + reduction_time, "peak_memory_mb": memory,
            })

    runs = pd.DataFrame(rows)
    out_dir = OUT_DIR / dataset
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_dir / "runs.csv", index=False)
    for variant, labels in first_seed_labels.items():
        np.save(out_dir / f"labels_{variant}.npy", labels)
        plot_confusion_matrix(build_confusion_matrix(y_true, labels), f"{algo.upper()} on {variant} - {dataset}",
                              out_dir / "plots" / f"cm_{variant}.png")

    value_cols = [c for c in runs.columns if c not in ("dataset", "algorithm", "variant", "seed")]
    summary = runs.groupby(["dataset", "algorithm", "variant"], sort=False)[value_cols].agg(["mean", "std"])
    summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(out_dir / "summary.csv", index=False)

    plot_clusters(dataset, algo, X, y_true, pca, first_seed_labels, spaces[PCA_KEY][2], out_dir / "plots")
    return summary


def _scatter(ax, Z, values, title, three_d=False, legend=False):
    groups = sorted(np.unique(values))
    cmap = plt.get_cmap("tab10" if len(groups) <= 10 else "tab20")
    for i, g in enumerate(groups):
        m = values == g
        points = (Z[m, 0], Z[m, 1], Z[m, 2]) if three_d else (Z[m, 0], Z[m, 1])
        ax.scatter(*points, s=10 if three_d else 12, alpha=0.7, color=cmap(i % cmap.N), label=str(g))
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    if three_d:
        ax.set_zticks([])
    if legend and len(groups) <= 20:
        ax.legend(fontsize=6, loc="upper right", bbox_to_anchor=(-0.04, 1.0), markerscale=1.2,
                  ncol=1 if len(groups) <= 10 else 2)


def plot_clusters(dataset, algo, X, y_true, pca, labels, k_pca, plot_dir):
    """One row for the PCA view and one for the Isomap view. The first column shows the true classes,
    the others show the clusters found on each input space.
    """
    name = algo.upper()
    colourings = [
        ("True classes", y_true),
        (f"{name} on original X ({X.shape[1]}D)", labels["original"]),
        (f"{name} on PCA {k_pca}D (90% var)", labels[PCA_KEY]),
        (f"{name} on Isomap 2D", labels["isomap_2d"]),
    ]
    views = [("PCA", pca.transform(X, n_components=3)),
             ("Isomap", np.load(RESULTS_DIR / "isomap" / dataset / "X_isomap_3d.npy"))]
    n_cols = len(colourings)

    fig, axes = plt.subplots(2, n_cols, figsize=(4.2 * n_cols, 8))
    for r, (view, Z) in enumerate(views):
        for c, (title, values) in enumerate(colourings):
            _scatter(axes[r, c], Z[:, :2], values, f"{title}\n[{view} 2D view, k={len(np.unique(values))}]",
                     legend=(c == 0))
    fig.suptitle(f"{name} clusters with and without dimensionality reduction - {dataset}", fontsize=13)
    save(fig, plot_dir / "clusters_2d_grid.png", rect=[0, 0, 1, 0.96])

    fig = plt.figure(figsize=(4.2 * n_cols, 8))
    for r, (view, Z) in enumerate(views):
        for c, (title, values) in enumerate(colourings):
            ax = fig.add_subplot(2, n_cols, r * n_cols + c + 1, projection="3d")
            _scatter(ax, Z, values, f"{title}\n[{view} 3D view]", three_d=True)
    fig.suptitle(f"{name} clusters (3D views) - {dataset}", fontsize=13)
    save(fig, plot_dir / "clusters_3d_grid.png", rect=[0, 0, 1, 0.96])


def plot_variant_comparison(summary):
    metrics = [("ari", "ARI (↑)"), ("nmi", "NMI (↑)"), ("silhouette", "Silhouette, orig. space (↑)"),
               ("ari_vs_original", "ARI vs original-X clusters (↑)"), ("total_time_sec", "Time incl. reduction (s)")]
    variants = summary["variant"].unique().tolist()
    x = np.arange(len(DATASETS))
    width = 0.8 / len(variants)
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4))
    for ax, (metric, title) in zip(axes, metrics):
        for i, variant in enumerate(variants):
            sub = summary[summary["variant"] == variant].set_index("dataset").reindex(DATASETS)
            ax.bar(x + (i - (len(variants) - 1) / 2) * width, sub[f"{metric}_mean"], width,
                   yerr=sub[f"{metric}_std"].fillna(0), capsize=2, label=variant)
        ax.set_xticks(x)
        ax.set_xticklabels(DATASETS)
        ax.set_title(title, fontsize=10)
        if metric == "total_time_sec":
            ax.set_yscale("log")
    axes[0].legend(fontsize=8)
    save(fig, OUT_DIR / "variant_comparison.png")


def write_markdown(algo, selection, summary):
    lines = ["# Clustering on Dimensionality-Reduced Data (Section 1.2, Tasks 3–4)\n",
             f"**Selected algorithm:** `{algo}`\n",
             f"**Criterion:** {SELECTION_CRITERION}\n",
             "## Algorithm selection (best configs, averaged over datasets)\n",
             "| Algorithm | Quality: ARI | NMI | Silhouette | Efficiency: time (s) | Stability: ARI std | "
             "Interpretability: mean abs(k − #classes) | Selected |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in selection.iterrows():
        lines.append(f"| `{r['algorithm']}` | {r['quality_mean_ari']:.3f} | {r['quality_mean_nmi']:.3f} | "
                     f"{r['quality_mean_silhouette']:.3f} | {r['efficiency_mean_runtime_sec']:.4f} | "
                     f"{r['stability_mean_ari_std']:.3f} | {r['interpretability_mean_abs_k_minus_classes']:.1f} | "
                     f"{'✅' if r['is_selected'] else ''} |")
    lines.append("\n> Internal metrics (Silhouette, DBI) are computed in the original feature space for every "
                 "variant so they are comparable. `Sil (reduced)` is measured in the space the algorithm saw.\n")
    for dataset, group in summary.groupby("dataset", sort=False):
        lines += [f"## {dataset}\n",
                  "| Variant | Dims | k | Silhouette | Sil (reduced) | DBI | ARI | NMI | F1-macro | "
                  "ARI vs original | Cluster time (s) | Reduction time (s) |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for _, r in group.iterrows():
            cells = [r["variant"], str(int(r["n_dims_mean"])), mean_std(r, "n_clusters_found", 1)]
            cells += [mean_std(r, c) for c in ["silhouette", "silhouette_reduced_space", "davies_bouldin",
                                               "ari", "nmi", "f1_macro", "ari_vs_original"]]
            cells += [mean_std(r, "cluster_time_sec", 4), f"{r['reduction_time_sec_mean']:.4f}"]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    (OUT_DIR / "reduced_tables.md").write_text("\n".join(lines))


if __name__ == "__main__":
    algo, detail, selection = select_algorithm()
    print(f"Selection table:\n{selection.to_string(index=False)}\n")
    print(f"Selected algorithm: {algo}\nCriterion: {SELECTION_CRITERION}\n")

    summaries = []
    for dataset in DATASETS:
        row = detail[(detail["algorithm"] == algo) & (detail["dataset"] == dataset)].iloc[0]
        params = json.loads(row["params_json"])
        print(f"[{algo}/{dataset}] params={params}")
        summary = run_dataset(algo, dataset, params)
        summaries.append(summary)
        cols = ["variant", "n_dims_mean", "n_clusters_found_mean", "silhouette_mean", "ari_mean",
                "ari_vs_original_mean", "cluster_time_sec_mean"]
        print(summary[cols].round(4).to_string(index=False), "\n")

    full = pd.concat(summaries, ignore_index=True)
    full.to_csv(OUT_DIR / "summary_all.csv", index=False)
    plot_variant_comparison(full)
    write_markdown(algo, selection, full)
    print(f"Saved to {OUT_DIR}")
