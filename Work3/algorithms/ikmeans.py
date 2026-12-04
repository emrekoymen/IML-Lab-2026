"""
G-Means (Hamerly & Elkan, NIPS 2003), an improved K-Means that learns K by itself.

We start from k_init clusters and run K-Means. Every cluster is then split in two along its first
principal component, and the split is kept only if an Anderson-Darling test says the cluster is not
Gaussian. This repeats until no cluster gets split. The p-value uses Stephens' correction, so any
alpha works (the paper uses 0.0001).

k_max and min_split_size are our own additions. On one-hot data the clusters almost never look
Gaussian, so without them G-Means keeps splitting.
"""

import math

import numpy as np
from scipy.stats import anderson

from algorithms.kmeans import kmeans_pp, sq_euclidean


def lloyd(X, centers, max_iter, tol):
    """Plain K-Means starting from the given centres. Clusters that end up empty are dropped."""
    centers = np.array(centers, dtype=float)
    for _ in range(max_iter):
        labels = sq_euclidean(X, centers).argmin(axis=1)
        keep = [k for k in range(len(centers)) if np.any(labels == k)]
        new_centers = np.array([X[labels == k].mean(axis=0) for k in keep])
        moved = (len(keep) != len(centers) or
                 np.sqrt(((new_centers - centers[keep]) ** 2).sum(axis=1)).max() >= tol)
        centers = new_centers
        if not moved:
            break
    return centers, sq_euclidean(X, centers).argmin(axis=1)


def anderson_pvalue(a):
    """p-value of the corrected Anderson-Darling statistic when the mean and variance are estimated
    from the data (D'Agostino & Stephens 1986, case 3).
    """
    if a >= 0.6:
        p = math.exp(1.2937 - 5.709 * a + 0.0186 * a ** 2)
    elif a >= 0.34:
        p = math.exp(0.9177 - 4.279 * a - 1.38 * a ** 2)
    elif a >= 0.2:
        p = 1.0 - math.exp(-8.318 + 42.796 * a - 59.938 * a ** 2)
    else:
        p = 1.0 - math.exp(-13.436 + 101.14 * a - 223.73 * a ** 2)
    return min(max(p, 0.0), 1.0)


class GMeans:
    def __init__(self, alpha=0.0001, k_init=1, k_max=30, min_split_size=25, max_rounds=50,
                 max_iter=300, tol=1e-4, random_state=None):
        self.alpha = alpha                    # smaller alpha -> fewer splits -> smaller K
        self.k_init = k_init
        self.k_max = k_max
        self.min_split_size = min_split_size  #smaller clusters are never tested
        self.max_rounds = max_rounds
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state      # only matters when k_init > 1 (k-means++ start)

    def _split_and_test(self, Xj, c):
        """Splits one cluster in two and runs the normality test on it. Returns (should_split, children)."""
        eigvals, eigvecs = np.linalg.eigh(np.atleast_2d(np.cov(Xj, rowvar=False)))
        lam, s = eigvals[-1], eigvecs[:, -1]
        if lam <= 1e-12:  #all points identical
            return False, None
        m = s * math.sqrt(2.0 * lam / math.pi)
        children, _ = lloyd(Xj, np.stack([c + m, c - m]), self.max_iter, self.tol)
        if len(children) < 2:
            return False, None

        v = children[0] - children[1]
        vv = float(v @ v)
        if vv <= 1e-12:
            return False, None
        proj = (Xj - c) @ v / vv
        std = proj.std()
        if std <= 1e-12:
            return False, None

        z = (proj - proj.mean()) / std
        n = len(z)
        a2 = float(anderson(z, dist="norm", method="interpolate").statistic)
        return anderson_pvalue(a2 * (1.0 + 4.0 / n - 25.0 / n ** 2)) < self.alpha, children

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        if self.k_init <= 1:
            centers = X.mean(axis=0, keepdims=True)
        else:
            centers = kmeans_pp(X, self.k_init, rng)
        centers, labels = lloyd(X, centers, self.max_iter, self.tol)

        k_history = [len(centers)]
        n_tests = n_splits = 0
        hit_k_max = False
        for n_rounds in range(1, self.max_rounds + 1):
            new_centers = []
            split_happened = False
            for j, c in enumerate(centers):
                Xj = X[labels == j]
                # number of centres if this one is split and the remaining ones are kept
                can_grow = len(new_centers) + 2 + (len(centers) - j - 1) <= self.k_max
                if not can_grow:
                    hit_k_max = True
                if len(Xj) < self.min_split_size or not can_grow:
                    new_centers.append(c)
                    continue
                n_tests += 1
                split, children = self._split_and_test(Xj, c)
                if split:
                    new_centers.extend(children)
                    n_splits += 1
                    split_happened = True
                else:
                    new_centers.append(c)

            if not split_happened:
                break
            centers, labels = lloyd(X, np.array(new_centers), self.max_iter, self.tol)
            k_history.append(len(centers))

        sse = float(sq_euclidean(X, centers)[np.arange(len(X)), labels].sum())
        self.labels_ = labels.astype(int)
        self.cluster_centers_ = centers
        self.extra_info_ = {
            "k_found": len(centers),
            "k_history": k_history,
            "n_rounds": n_rounds,
            "n_tests": n_tests,
            "n_splits": n_splits,
            "hit_k_max": hit_k_max,
            "sse": round(sse, 4),
        }
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_
