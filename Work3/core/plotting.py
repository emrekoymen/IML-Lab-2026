"""
Plot helpers shared by the experiment scripts. All figures are saved as 150 dpi PNGs.
"""

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def save(fig, path, rect=None):
    fig.tight_layout(rect=rect)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, title, save_path):
    """Heatmap of the true classes (rows) against the cluster ids (columns)."""
    fig, ax = plt.subplots(figsize=(max(6, cm.shape[1] * 0.7), max(4, cm.shape[0] * 0.5)))
    im = ax.imshow(cm.values, aspect="auto", cmap="Blues")
    ax.set_xticks(range(cm.shape[1]))
    ax.set_yticks(range(cm.shape[0]))
    ax.set_xticklabels(cm.columns, rotation=45, ha="right")
    ax.set_yticklabels(cm.index)
    ax.set_xlabel("Cluster ID")
    ax.set_ylabel("True Class")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Count")
    thresh = cm.values.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm.values[i, j] > thresh else "black")
    save(fig, save_path)


def plot_k_distance(distances, k, dataset, metric, save_path):
    """Sorted distances to the k-th nearest neighbour. We read DBSCAN's eps off the knee of this curve."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.sort(distances)[::-1], linewidth=1.2)
    ax.set_xlabel("Points (sorted by distance)")
    ax.set_ylabel(f"{k}-NN distance ({metric})")
    ax.set_title(f"k-distance plot - {dataset} (k={k}, metric={metric})")
    save(fig, save_path)


def plot_metric_curve(df, x_col, y_cols, title, save_path, x_label=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    for y in y_cols:
        ax.plot(df[x_col], df[y], marker="o", label=y)
    ax.set_xlabel(x_label or x_col)
    ax.set_title(title)
    ax.legend()
    save(fig, save_path)


def plot_dbscan_sensitivity(df, x_col, title, save_path):
    """Show clustering scores above the noise percentage and cluster count."""
    fig, (scores, noise) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    scores.plot(df[x_col], df["silhouette_mean"], marker="o", label="silhouette_mean")
    scores.plot(df[x_col], df["ari_mean"], marker="s", label="ari_mean")
    scores.set_ylabel("Score")
    scores.set_title(title)
    scores.legend()

    noise_line, = noise.plot(df[x_col], df["noise_pct_mean"], marker="o", color="tab:green", label="noise_pct (%)")
    noise.set_ylabel("Noise (%)", color="tab:green")
    noise.set_xlabel(x_col)

    clusters = noise.twinx()
    cluster_line, = clusters.plot(df[x_col], df["n_clusters_found_mean"], marker="^", linestyle="--",
                                  color="tab:red", label="n_clusters")
    clusters.set_ylabel("Clusters found", color="tab:red")
    clusters.grid(False)
    noise.legend(handles=[noise_line, cluster_line])
    save(fig, save_path)


def plot_param_heatmap(df, row_col, col_col, value_col, title, save_path):
    """Heatmap of value_col over two hyperparameters, averaged over everything else."""
    pivot = df.pivot_table(index=row_col, columns=col_col, values=value_col, aggfunc="mean")
    fig, ax = plt.subplots(figsize=(max(5, pivot.shape[1] * 0.8), max(4, pivot.shape[0] * 0.6)))
    im = ax.imshow(pivot.values.astype(float), aspect="auto", cmap="viridis")
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel(col_col)
    ax.set_ylabel(row_col)
    ax.set_title(f"{title} ({value_col})")
    fig.colorbar(im, ax=ax, label=value_col)
    save(fig, save_path)


def plot_bar(labels, values, title, xlabel, ylabel, save_path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, values, color="steelblue", edgecolor="white")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    save(fig, save_path)
