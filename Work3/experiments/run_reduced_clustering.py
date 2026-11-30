"""
Clustering on dimensionality-reduced data + cluster visualisation — Section 1.2 Tasks 3–4.

1. Select the best algorithm among the from-scratch partitional methods
   (K-Means, G-Means IKM, CLARANS) using their best configs from
   results/<algo>/<dataset>/summary.csv. The criterion is stated explicitly
   (see SELECTION_CRITERION) and the table also reports efficiency, stability
   and interpretability so the trade-offs are visible.
2. Re-run that algorithm (same hyperparameters, SEEDS) on:
     - original X                  (baseline)
     - PCA, k = components for 90% variance  (main reduced space)
     - PCA 2D
     - Isomap 2D (embedding produced by run_visualization.py)
   Internal metrics are always computed in the ORIGINAL feature space so the
   variants are comparable; silhouette in the reduced space is reported too.
   `ari_vs_original` measures how similar the clusters are to the full-X ones.
3. Plot clusters (original-X labels and PCA-reduced labels) on PCA 2D/3D and
   Isomap 2D/3D, next to the true classes.

Prerequisite: run experiments/run_visualization.py (PCA/Isomap outputs) and the
run_kmeans / run_ikmeans / run_clarans sweeps first.

Outputs → results/reduced/
"""

import json
import sys
import time
import tracemalloc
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
from core.plotting import SAVE_KWARGS, plot_confusion_matrix
from core.preprocessing import load_preprocessed

DATASETS = ["glass", "hypothyroid", "soybean"]
CANDIDATES = ["kmeans", "ikmeans", "clarans"]
SEEDS = [0, 1, 2, 3, 4]
PCA_VAR_THRESHOLD = 0.90

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_DIR = RESULTS_DIR / "reduced"

SELECTION_CRITERION = (
    "Clustering quality = mean ARI of each algorithm's best (internally selected) config, "
    "averaged over the three datasets. ARI is used only to compare already-tuned algorithms, "
    "never to tune hyperparameters. Ties (<0.01) are broken by stability (lower mean ARI std)."
)

FACTORIES = {
    "kmeans": lambda p, s: KMeans(**p, random_state=s),
    "ikmeans": lambda p, s: GMeans(**p, random_state=s),
    "clarans": lambda p, s: CLARANS(**p, random_state=s),
}


# ---------------------------------------------------------------------------
# 1. Algorithm selection
# ---------------------------------------------------------------------------

def _best_row(algo: str, dataset: str) -> pd.Series:
    df = pd.read_csv(RESULTS_DIR / algo / dataset / "summary.csv")
    best = df[df["is_best"].astype(str).str.lower() == "true"]
    if len(best) != 1:
        raise ValueError(f"{algo}/{dataset}: expected 1 is_best row, got {len(best)}")
    return best.iloc[0]


def select_best_algorithm() -> tuple[str, pd.DataFrame]:
    rows = []
    for algo in CANDIDATES:
        for ds in DATASETS:
            b = _best_row(algo, ds)
            n_classes = load_preprocessed(ds)[2]["n_classes"]
            rows.append({
                "algorithm": algo,
                "dataset": ds,
                "params_json": b["params_json"],
                "k_found": b["n_clusters_found_mean"],
                "n_classes": n_classes,
                "silhouette": b["silhouette_mean"],
                "davies_bouldin": b["davies_bouldin_mean"],
                "ari": b["ari_mean"],
                "ari_std": 0.0 if pd.isna(b["ari_std"]) else b["ari_std"],
                "nmi": b["nmi_mean"],
                "f1_macro": b["f1_macro_mean"],
                "runtime_sec": b["runtime_sec_mean"],
            })
    detail = pd.DataFrame(rows)

    agg = detail.groupby("algorithm", sort=False).agg(
        quality_mean_ari=("ari", "mean"),
        quality_mean_nmi=("nmi", "mean"),
        quality_mean_silhouette=("silhouette", "mean"),
        efficiency_mean_runtime_sec=("runtime_sec", "mean"),
        stability_mean_ari_std=("ari_std", "mean"),
        interpretability_mean_abs_k_minus_classes=(
            "k_found", lambda s: float(np.mean(np.abs(s.values - detail.loc[s.index, "n_classes"].values)))),
    ).reset_index()

    ranked = agg.sort_values(["quality_mean_ari", "stability_mean_ari_std"], ascending=[False, True])
    top = ranked.iloc[0]
    if len(ranked) > 1 and top["quality_mean_ari"] - ranked.iloc[1]["quality_mean_ari"] < 0.01:
        tied = ranked[ranked["quality_mean_ari"] >= top["quality_mean_ari"] - 0.01]
        top = tied.sort_values("stability_mean_ari_std").iloc[0]
    agg["is_selected"] = agg["algorithm"] == top["algorithm"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    detail.to_csv(OUT_DIR / "selection_detail.csv", index=False)
    agg.round(4).to_csv(OUT_DIR / "algorithm_selection.csv", index=False)
    return str(top["algorithm"]), detail


# ---------------------------------------------------------------------------
# 2. Clustering on original vs reduced spaces
# ---------------------------------------------------------------------------

def _fit(algo: str, params: dict, seed: int, Z: np.ndarray):
    model = FACTORIES[algo](params, seed)
    tracemalloc.start()
    t0 = time.perf_counter()
    labels = np.asarray(model.fit_predict(Z), dtype=int)
    dt = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return labels, dt, peak / 1024 ** 2


def _reduced_spaces(dataset: str, X: np.ndarray) -> dict:
    """Return {variant: (Z, reduction_time_sec)}."""
    t0 = time.perf_counter()
    pca = MyPCA().fit(X)
    pca_time = time.perf_counter() - t0
    k90 = pca.n_components_for_variance(PCA_VAR_THRESHOLD)

    iso_dir = RESULTS_DIR / "isomap" / dataset
    iso_path = iso_dir / "X_isomap_2d.npy"
    if not iso_path.exists():
        raise FileNotFoundError(f"{iso_path} missing — run experiments/run_visualization.py first")
    sweep = pd.read_csv(iso_dir / "isomap_sweep.csv")
    iso_time = float(sweep.loc[sweep["is_selected"].astype(str).str.lower() == "true", "fit_time_sec"].iloc[0])

    return {
        "original": (X, 0.0, X.shape[1]),
        f"pca_{int(PCA_VAR_THRESHOLD * 100)}var": (pca.transform(X, n_components=k90), pca_time, k90),
        "pca_2d": (pca.transform(X, n_components=2), pca_time, 2),
        "isomap_2d": (np.load(iso_path), iso_time, 2),
    }, pca


def run_dataset(algo: str, dataset: str, params: dict) -> tuple[pd.DataFrame, dict]:
    X, y_true, meta = load_preprocessed(dataset)
    spaces, pca = _reduced_spaces(dataset, X)

    rows, labels_seed0 = [], {}
    ref_labels = {}  # original-space labels per seed, for ari_vs_original
    for variant, (Z, red_time, n_dims) in spaces.items():
        for seed in SEEDS:
            labels, dt, mem = _fit(algo, params, seed, Z)
            res = evaluate_clustering(X, labels, y_true)  # internal metrics in ORIGINAL space
            if variant == "original":
                ref_labels[seed] = labels
            n_lab = len(np.unique(labels[labels != -1]))
            sil_red = float(silhouette_score(Z, labels)) if 1 < n_lab < len(Z) else np.nan
            rows.append({
                "dataset": dataset, "algorithm": algo, "variant": variant, "n_dims": n_dims,
                "seed": seed, **{k: v for k, v in res.items() if not isinstance(v, (dict, list))},
                "silhouette_reduced_space": sil_red,
                "ari_vs_original": float(adjusted_rand_score(ref_labels[seed], labels)),
                "cluster_time_sec": dt, "reduction_time_sec": red_time,
                "total_time_sec": dt + red_time, "peak_memory_mb": mem,
            })
            if seed == SEEDS[0]:
                labels_seed0[variant] = labels

    runs = pd.DataFrame(rows)
    ds_dir = OUT_DIR / dataset
    (ds_dir / "plots").mkdir(parents=True, exist_ok=True)
    runs.to_csv(ds_dir / "runs.csv", index=False)
    for variant, lab in labels_seed0.items():
        np.save(ds_dir / f"labels_{variant}.npy", lab)
        plot_confusion_matrix(build_confusion_matrix(y_true, lab),
                              f"{algo.upper()} on {variant} — {dataset}",
                              ds_dir / "plots" / f"cm_{variant}.png")

    num_cols = [c for c in runs.columns if c not in ("dataset", "algorithm", "variant", "seed")
                and pd.api.types.is_numeric_dtype(runs[c])]
    summary = runs.groupby(["dataset", "algorithm", "variant"], sort=False)[num_cols].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(ds_dir / "summary.csv", index=False)

    plot_clusters(dataset, algo, X, y_true, pca, labels_seed0, spaces, ds_dir / "plots")
    return summary, labels_seed0


# ---------------------------------------------------------------------------
# 3. Visualisation
# ---------------------------------------------------------------------------

def _colors(values: np.ndarray) -> tuple[list, dict]:
    uniq = sorted(np.unique(values), key=lambda v: (str(type(v)), v))
    cmap = plt.get_cmap("tab10" if len(uniq) <= 10 else "tab20")
    return uniq, {u: cmap(i % cmap.N) for i, u in enumerate(uniq)}


def _scatter(ax, Z, values, title, three_d=False, legend=False):
    uniq, cols = _colors(values)
    for u in uniq:
        m = values == u
        pts = (Z[m, 0], Z[m, 1], Z[m, 2]) if three_d else (Z[m, 0], Z[m, 1])
        ax.scatter(*pts, s=10 if three_d else 12, alpha=0.7, color=cols[u], label=str(u))
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    if three_d:
        ax.set_zticks([])
    if legend and len(uniq) <= 20:
        ax.legend(fontsize=6, loc="upper right", bbox_to_anchor=(-0.04, 1.0), markerscale=1.2,
                  ncol=1 if len(uniq) <= 10 else 2)


def plot_clusters(dataset, algo, X, y_true, pca, labels, spaces, plot_dir: Path) -> None:
    red_key = f"pca_{int(PCA_VAR_THRESHOLD * 100)}var"
    k90 = spaces[red_key][2]
    Z_pca3 = pca.transform(X, n_components=3)
    iso_dir = RESULTS_DIR / "isomap" / dataset
    Z_iso2 = np.load(iso_dir / "X_isomap_2d.npy")
    Z_iso3 = np.load(iso_dir / "X_isomap_3d.npy")

    cols = [
        ("True classes", y_true),
        (f"{algo.upper()} on original X ({X.shape[1]}D)", labels["original"]),
        (f"{algo.upper()} on PCA {k90}D (90% var)", labels[red_key]),
        (f"{algo.upper()} on Isomap 2D", labels["isomap_2d"]),
    ]
    views = [("PCA", Z_pca3), ("Isomap", Z_iso3)]

    # 2D grid: rows = visualisation space, cols = colouring
    fig, axes = plt.subplots(2, len(cols), figsize=(4.2 * len(cols), 8))
    for r, (vname, Z) in enumerate(views):
        for c, (cname, vals) in enumerate(cols):
            k = len(np.unique(vals))
            _scatter(axes[r, c], Z[:, :2], vals, f"{cname}\n[{vname} 2D view, k={k}]", legend=(c == 0))
    fig.suptitle(f"{algo.upper()} clusters with and without dimensionality reduction — {dataset}", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(plot_dir / "clusters_2d_grid.png", **SAVE_KWARGS)
    plt.close(fig)

    # 3D grid
    fig = plt.figure(figsize=(4.2 * len(cols), 8))
    for r, (vname, Z) in enumerate(views):
        for c, (cname, vals) in enumerate(cols):
            ax = fig.add_subplot(2, len(cols), r * len(cols) + c + 1, projection="3d")
            _scatter(ax, Z, vals, f"{cname}\n[{vname} 3D view]", three_d=True)
    fig.suptitle(f"{algo.upper()} clusters (3D views) — {dataset}", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(plot_dir / "clusters_3d_grid.png", **SAVE_KWARGS)
    plt.close(fig)


def plot_variant_comparison(summary: pd.DataFrame) -> None:
    metrics = [("ari", "ARI (↑)"), ("nmi", "NMI (↑)"), ("silhouette", "Silhouette, orig. space (↑)"),
               ("ari_vs_original", "ARI vs original-X clusters (↑)"), ("total_time_sec", "Time incl. reduction (s)")]
    datasets = [d for d in DATASETS if d in summary["dataset"].values]
    variants = summary["variant"].unique().tolist()
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4))
    x = np.arange(len(datasets))
    w = 0.8 / len(variants)
    for ax, (m, title) in zip(axes, metrics):
        for i, v in enumerate(variants):
            sub = summary[summary["variant"] == v].set_index("dataset").reindex(datasets)
            ax.bar(x + (i - (len(variants) - 1) / 2) * w, sub[f"{m}_mean"], w,
                   yerr=sub[f"{m}_std"].fillna(0), capsize=2, label=v)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets)
        ax.set_title(title, fontsize=10)
        if m == "total_time_sec":
            ax.set_yscale("log")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "variant_comparison.png", **SAVE_KWARGS)
    plt.close(fig)


def write_markdown(algo: str, selection: pd.DataFrame, summary: pd.DataFrame) -> None:
    def fmt(r, c, d=3):
        m, s = r[f"{c}_mean"], r[f"{c}_std"]
        return "—" if pd.isna(m) else (f"{m:.{d}f}" if pd.isna(s) or s == 0 else f"{m:.{d}f} ± {s:.{d}f}")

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
                 "variant so they are comparable; `Sil (reduced)` is measured in the space the algorithm saw.\n")
    for ds, grp in summary.groupby("dataset", sort=False):
        lines += [f"## {ds}\n",
                  "| Variant | Dims | k | Silhouette | Sil (reduced) | DBI | ARI | NMI | F1-macro | "
                  "ARI vs original | Cluster time (s) | Reduction time (s) |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for _, r in grp.iterrows():
            lines.append(f"| {r['variant']} | {int(r['n_dims_mean'])} | {fmt(r, 'n_clusters_found', 1)} | "
                         f"{fmt(r, 'silhouette')} | {fmt(r, 'silhouette_reduced_space')} | {fmt(r, 'davies_bouldin')} | "
                         f"{fmt(r, 'ari')} | {fmt(r, 'nmi')} | {fmt(r, 'f1_macro')} | {fmt(r, 'ari_vs_original')} | "
                         f"{fmt(r, 'cluster_time_sec', 4)} | {r['reduction_time_sec_mean']:.4f} |")
        lines.append("")
    (OUT_DIR / "reduced_tables.md").write_text("\n".join(lines))


def main():
    algo, detail = select_best_algorithm()
    selection = pd.read_csv(OUT_DIR / "algorithm_selection.csv")
    print(f"Selection table:\n{selection.to_string(index=False)}\n")
    print(f"Selected algorithm: {algo}\nCriterion: {SELECTION_CRITERION}\n")

    summaries = []
    for ds in DATASETS:
        params = json.loads(detail[(detail["algorithm"] == algo) & (detail["dataset"] == ds)]["params_json"].iloc[0])
        print(f"[{algo}/{ds}] params={params}")
        summary, _ = run_dataset(algo, ds, params)
        summaries.append(summary)
        cols = ["variant", "n_dims_mean", "n_clusters_found_mean", "silhouette_mean", "ari_mean",
                "ari_vs_original_mean", "cluster_time_sec_mean"]
        print(summary[cols].round(4).to_string(index=False), "\n")

    full = pd.concat(summaries, ignore_index=True)
    full.to_csv(OUT_DIR / "summary_all.csv", index=False)
    plot_variant_comparison(full)
    write_markdown(algo, selection, full)
    print(f"Saved → {OUT_DIR}")


if __name__ == "__main__":
    main()
