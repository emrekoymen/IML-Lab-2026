"""
K-Means (Lloyd's algorithm) from scratch.

init can be "random", "kmeans++" or a (K, d) array of starting centroids. With metric="manhattan"
points are assigned by L1 distance but the centroids are still means, so convergence is not
guaranteed.
"""

import numpy as np


def sq_euclidean(X, C):
    """Squared distance from every point to every centre, shape (n, K). Written as a matrix
    product instead of broadcasting, which is a lot faster.
    """
    d2 = (X ** 2).sum(axis=1)[:, None] + (C ** 2).sum(axis=1)[None, :] - 2.0 * X @ C.T
    return np.maximum(d2, 0.0)  # rounding can give tiny negative values


def manhattan(X, C):
    return np.stack([np.abs(X - c).sum(axis=1) for c in C], axis=1)


def kmeans_pp(X, k, rng):
    """k-means++ seeding (Arthur & Vassilvitskii, 2007). Each new centre is a random point, and points
    far from the centres picked so far are more likely to be chosen.
    """
    n = X.shape[0]
    centers = [X[rng.integers(n)]]
    d2 = sq_euclidean(X, centers[0][None, :])[:, 0]
    for _ in range(1, k):
        total = d2.sum()
        probs = d2 / total if total > 0 else np.full(n, 1.0 / n)
        centers.append(X[rng.choice(n, p=probs)])
        d2 = np.minimum(d2, sq_euclidean(X, centers[-1][None, :])[:, 0])
    return np.array(centers, dtype=float)


class KMeans:
    def __init__(self, n_clusters=3, init="random", metric="sqeuclidean", max_iter=300, tol=1e-4,
                 random_state=None):
        self.n_clusters = n_clusters
        self.init = init
        self.metric = metric
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        distance = {"sqeuclidean": sq_euclidean, "manhattan": manhattan}[self.metric]

        if self.init == "kmeans++":
            centroids = kmeans_pp(X, self.n_clusters, rng)
        elif self.init == "random":
            centroids = X[rng.choice(X.shape[0], size=self.n_clusters, replace=False)].copy()
        else:
            centroids = np.array(self.init, dtype=float)

        converged = False
        n_empty_fixes = 0
        for n_iter in range(1, self.max_iter + 1):
            D = distance(X, centroids)
            labels = D.argmin(axis=1)

            new_centroids = centroids.copy()
            for k in range(self.n_clusters):
                members = X[labels == k]
                if len(members) > 0:
                    new_centroids[k] = members.mean(axis=0)
                else:
                    #empty cluster: restart it at the point that is farthest from its centroid
                    far = D[np.arange(len(X)), labels].argmax()
                    new_centroids[k] = X[far]
                    labels[far] = k
                    n_empty_fixes += 1

            shift = np.sqrt(((new_centroids - centroids) ** 2).sum(axis=1)).max()
            centroids = new_centroids
            if shift < self.tol:
                converged = True
                break

        D = distance(X, centroids)
        labels = D.argmin(axis=1)
        sse = float(sq_euclidean(X, centroids)[np.arange(len(X)), labels].sum())
        self.labels_ = labels.astype(int)
        self.cluster_centers_ = centroids
        self.extra_info_ = {
            "n_iter": n_iter,
            "converged": converged,
            "sse": round(sse, 4),
            "objective": round(float(D[np.arange(len(X)), labels].sum()), 4),  #in the chosen metric
            "n_empty_fixes": n_empty_fixes,
        }
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_
