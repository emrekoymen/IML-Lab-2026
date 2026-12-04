"""
All clustering metrics we report.

The internal ones (silhouette, Davies-Bouldin, Calinski-Harabasz) only look at X and the labels,
so we use them to choose hyperparameters. They skip noise points (label -1). The external ones
(ARI, NMI, purity, F1) need y_true, so we only look at them after choosing.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             f1_score, normalized_mutual_info_score, silhouette_score)


def evaluate_clustering(X, labels, y_true):
    labels = np.asarray(labels, dtype=int)
    mask = labels != -1
    n_clusters = len(np.unique(labels[mask]))
    noise_count = int((~mask).sum())

    sil = dbi = ch = np.nan
    #the internal indices are only defined for 2 <= n_clusters < n_points
    if 2 <= n_clusters < mask.sum():
        sil = round(float(silhouette_score(X[mask], labels[mask])), 4)
        dbi = round(float(davies_bouldin_score(X[mask], labels[mask])), 4)
        ch = round(float(calinski_harabasz_score(X[mask], labels[mask])), 4)

    return {
        "n_clusters_found": n_clusters,
        "noise_count": noise_count,
        "noise_pct": round(noise_count / len(labels) * 100, 2),
        "silhouette": sil,
        "davies_bouldin": dbi,
        "calinski_harabasz": ch,
        "ari": round(float(adjusted_rand_score(y_true, labels)), 4),
        "nmi": round(float(normalized_mutual_info_score(y_true, labels)), 4),
        "purity": round(purity(y_true, labels), 4),
        "f1_macro": round(hungarian_f1(y_true, labels), 4),
    }


def purity(y_true, labels):
    """Fraction of points that are in the majority class of their cluster. Noise points count as wrong."""
    total = 0
    for c in np.unique(labels):
        if c != -1:
            total += np.unique(y_true[labels == c], return_counts=True)[1].max()
    return total / len(y_true)


def hungarian_f1(y_true, labels):
    """Matches every cluster to one class with the Hungarian algorithm and returns the macro F1.
    Noise and clusters left without a class count as errors.
    """
    classes = np.unique(y_true)
    clusters = np.unique(labels[labels != -1])
    if len(clusters) == 0:
        return 0.0

    class_idx = {c: i for i, c in enumerate(classes)}
    cluster_idx = {c: i for i, c in enumerate(clusters)}
    overlap = np.zeros((len(classes), len(clusters)), dtype=int)
    for t, c in zip(y_true, labels):
        if c != -1:
            overlap[class_idx[t], cluster_idx[c]] += 1

    rows, cols = linear_sum_assignment(-overlap)
    cluster_to_class = {clusters[c]: classes[r] for r, c in zip(rows, cols)}
    predicted = np.array([cluster_to_class.get(c, "__noise__") for c in labels])
    return float(f1_score(y_true, predicted, labels=classes, average="macro", zero_division=0))


def build_confusion_matrix(y_true, labels):
    return pd.crosstab(pd.Series(y_true, name="true"), pd.Series(labels, name="cluster"))
