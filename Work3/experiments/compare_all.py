"""
Cross-algorithm comparison (Section 1.1.2). Takes the best config of every algorithm on every
dataset and writes the tables and bar charts to results/comparison/.

Usage: python experiments/compare_all.py   (after all run_<algo>.py scripts)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.plotting import save
from core.runner import RESULTS_DIR, mean_std

OUT_DIR = RESULTS_DIR / "comparison"
PLOT_DIR = OUT_DIR / "plots"
ALGORITHMS = ["dbscan", "birch", "kmeans", "ikmeans", "clarans", "fcm"]
DATASETS = ["glass", "soybean", "hypothyroid"]  #by number of samples
# (metric, higher is better)
METRICS = [("silhouette", True), ("davies_bouldin", False), ("calinski_harabasz", True),
           ("ari", True), ("nmi", True), ("purity", True), ("f1_macro", True)]


def load_best_results():
    frames = []
    for algo in ALGORITHMS:
        for path in sorted((RESULTS_DIR / algo).glob("*/summary.csv")):
            df = pd.read_csv(path)
            frames.append(df[df["is_best"]])
    best = pd.concat(frames, ignore_index=True)
    best["dataset"] = pd.Categorical(best["dataset"], categories=DATASETS, ordered=True)
    best["algorithm"] = pd.Categorical(best["algorithm"], categories=ALGORITHMS, ordered=True)
    return best.sort_values(["dataset", "algorithm"]).reset_index(drop=True)


def write_markdown_tables(best, path):
    lines = [
        "# Cross-Algorithm Comparison (Best Config per Dataset)\n",
        "> Internal metrics are Euclidean on non-noise samples. External metrics compare against `y_true` post-hoc "
        "(Macro-F1 after maximum-overlap Hungarian alignment).\n",
    ]
    cols = [("Algorithm", None), ("k", "n_clusters_found", 1), ("Noise%", "noise_pct", 1),
            ("Silhouette", "silhouette", 3), ("DBI", "davies_bouldin", 3), ("CH", "calinski_harabasz", 1),
            ("ARI", "ari", 3), ("NMI", "nmi", 3), ("Purity", "purity", 3), ("F1-macro", "f1_macro", 3),
            ("Fit Time (s)", "runtime_sec", 4), ("Mem (MiB)", "peak_memory_mb", 2)]
    for dataset, group in best.groupby("dataset", observed=True):
        lines += [f"## {dataset}\n",
                  "| " + " | ".join(c[0] for c in cols) + " |",
                  "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, row in group.iterrows():
            cells = [f"`{row['algorithm']}`"] + [mean_std(row, col, d) for _, col, d in cols[1:]]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    path.write_text("\n".join(lines))


def metric_winners(best):
    """For each dataset, which algorithm gets the best value of each metric."""
    rows = []
    for dataset, group in best.groupby("dataset", observed=True):
        row = {"dataset": dataset, "scope": "selected_best_configs"}
        for metric, higher_better in METRICS:
            values = group[f"{metric}_mean"].dropna()
            if values.empty:
                row[metric] = "n/a"
                continue
            winner = group.loc[values.idxmax() if higher_better else values.idxmin()]
            row[metric] = f"{winner['algorithm']} ({winner[f'{metric}_mean']:.3f})"
        rows.append(row)
    return pd.DataFrame(rows)


def grouped_bars(ax, x, series, errors, labels):
    width = 0.75 / len(series)
    for i, (values, err, label) in enumerate(zip(series, errors, labels)):
        ax.bar(x + (i - (len(series) - 1) / 2) * width, values, width, yerr=err, capsize=3, label=label)
    ax.set_xticks(x)


def plot_external(best):
    metrics = [("ari", "ARI"), ("nmi", "NMI"), ("purity", "Purity"), ("f1_macro", "F1-macro")]
    for dataset, group in best.groupby("dataset", observed=True):
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        grouped_bars(ax, np.arange(len(metrics)),
                     [[row[f"{m}_mean"] for m, _ in metrics] for _, row in group.iterrows()],
                     [[np.nan_to_num(row[f"{m}_std"]) for m, _ in metrics] for _, row in group.iterrows()],
                     [str(a).upper() for a in group["algorithm"]])
        ax.set_xticklabels([label for _, label in metrics])
        ax.set_ylabel("Score")
        ax.set_ylim(min(0.0, ax.get_ylim()[0]), 1.05)
        ax.set_title(f"External Clustering Metrics - {dataset}")
        ax.legend()
        save(fig, PLOT_DIR / f"comparison_external_{dataset}.png")


def plot_internal(best):
    metrics = [("silhouette", "Silhouette (↑)"), ("davies_bouldin", "Davies–Bouldin (↓)"),
               ("calinski_harabasz", "Calinski–Harabasz (↑)")]
    for dataset, group in best.groupby("dataset", observed=True):
        algos = [str(a).upper() for a in group["algorithm"]]
        x = np.arange(len(algos))
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, (m, label) in zip(axes, metrics):
            values = group[f"{m}_mean"].to_numpy(dtype=float)
            errors = group[f"{m}_std"].fillna(0.0).to_numpy(dtype=float)
            ok = np.isfinite(values)
            ax.bar(x[ok], values[ok], yerr=errors[ok], capsize=3, color="steelblue", edgecolor="white")
            for i in np.where(~ok)[0]:  # e.g. a single cluster has no silhouette
                ax.text(i, 0.02, "N/A", ha="center", va="bottom", fontsize=9, color="gray")
            ax.set_xticks(x)
            ax.set_xticklabels(algos, rotation=30, ha="right")
            ax.set_title(label)
        fig.suptitle(f"Internal Clustering Metrics - {dataset}", fontsize=13)
        save(fig, PLOT_DIR / f"comparison_internal_{dataset}.png", rect=[0, 0, 1, 0.94])


def plot_runtime_memory(best):
    labels = {"glass": "glass\n(214×9)", "soybean": "soybean\n(683×99)", "hypothyroid": "hypothyroid\n(3772×51)"}
    x = np.arange(len(DATASETS))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, col, ylabel, title in [(ax1, "runtime_sec", "Fit Time (sec)", "Across-Dataset Fit Time"),
                                   (ax2, "peak_memory_mb", "Peak Traced Memory (MiB)",
                                    "Across-Dataset Peak Traced Memory")]:
        per_algo = [best[best["algorithm"] == a].set_index("dataset").reindex(DATASETS) for a in ALGORITHMS]
        grouped_bars(ax, x, [t[f"{col}_mean"] for t in per_algo], [t[f"{col}_std"].fillna(0) for t in per_algo],
                     [a.upper() for a in ALGORITHMS])
        ax.set_xticklabels([labels[d] for d in DATASETS])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
    save(fig, PLOT_DIR / "runtime_memory_scaling.png")


if __name__ == "__main__":
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    best = load_best_results()
    best.to_csv(OUT_DIR / "best_per_dataset.csv", index=False)
    write_markdown_tables(best, OUT_DIR / "best_tables.md")
    winners = metric_winners(best)
    winners.to_csv(OUT_DIR / "metric_agreement.csv", index=False)
    plot_external(best)
    plot_internal(best)
    plot_runtime_memory(best)
    print(f"Metric winners (best config of each algorithm):\n{winners.to_string(index=False)}")
    print(f"\nSaved tables and plots to {OUT_DIR}")
