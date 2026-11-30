"""
K-Means from scratch (NumPy only, no sklearn).

Algorithm (Lloyd / MacQueen 1967):
  1. Select K points as initial centroids.
  2. repeat
  3.     ASSIGN : form K clusters by assigning each point to its closest centroid.
  4.     UPDATE : recompute the centroid of each cluster (mean of its points).
  5. until the centroids do not change (shift < tol) or max_iter is reached.

Objective minimised (squared Euclidean):
    SSE = sum_i || x_i - c_{label(i)} ||^2

Parameters
----------
n_clusters   : K, number of clusters.
init         : "random"   -> K distinct data points chosen uniformly at random (MacQueen).
               "kmeans++" -> D^2-weighted seeding (Arthur & Vassilvitskii, 2007). Only the
                             initialisation changes; steps 2-5 are identical.
               array (K, d) -> the user gives the K initial centroids directly.
metric       : distance used in the ASSIGN step.
               "sqeuclidean" -> squared Euclidean (default). The mean is exactly the point
                                that minimises the sum of squared distances, so the UPDATE
                                step is theoretically correct and SSE never increases.
               "manhattan"   -> L1 distance. The UPDATE step still uses the mean, but the
                                point minimising the sum of L1 distances is the coordinate-wise
                                MEDIAN, not the mean. The two steps then optimise different
                                objectives, so convergence of the L1 cost is not guaranteed
                                (it can oscillate).
max_iter     : maximum number of ASSIGN/UPDATE iterations.
tol          : stop when the largest centroid shift is below tol.
random_state : seed for reproducibility (the runner passes seeds 0..4).

After fit_predict, extra_info_ contains (logged automatically by core/runner.py):
    n_iter, converged, sse, objective, n_empty_fixes
"""

import numpy as np


# ---------------------------------------------------------------------------
# Distance helpers
# ---------------------------------------------------------------------------

def _sq_euclidean(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """(n, K) matrix of squared Euclidean distances, computed without a (n, K, d) array:
    ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c"""
    d2 = (X ** 2).sum(axis=1)[:, None] + (C ** 2).sum(axis=1)[None, :] - 2.0 * X @ C.T
    return np.maximum(d2, 0.0)          # remove tiny negative values from rounding


def _manhattan(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """(n, K) matrix of L1 distances (loop over centroids keeps memory at O(n*d))."""
    return np.stack([np.abs(X - c).sum(axis=1) for c in C], axis=1)


_DISTANCES = {"sqeuclidean": _sq_euclidean, "manhattan": _manhattan}


# ---------------------------------------------------------------------------
# K-Means
# ---------------------------------------------------------------------------

class KMeans:
    def __init__(
        self,
        n_clusters: int = 3,
        init: str = "random",
        metric: str = "sqeuclidean",
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = None,
    ):
        # init can be a method name OR an array of K user-given initial centroids :
        # "users are required to specify ... the cluster centroids corresponding to k")
        if isinstance(init, str) and init not in ("random", "kmeans++"):
            raise ValueError(f"init must be 'random', 'kmeans++' or a (K, d) array, got {init!r}")
        if metric not in _DISTANCES:
            raise ValueError(f"metric must be one of {list(_DISTANCES)}, got {metric!r}")
        self.n_clusters = n_clusters
        self.init = init
        self.metric = metric
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.extra_info_: dict = {}

    # ------------------------------------------------------------ step 1: init
    def _init_random(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        idx = rng.choice(X.shape[0], size=self.n_clusters, replace=False)
        return X[idx].copy()

    def _init_kmeans_pp(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = X.shape[0]
        centroids = [X[rng.integers(n)]]                       # 1a: first centre at random
        closest_d2 = _sq_euclidean(X, centroids[0][None, :])[:, 0]
        for _ in range(1, self.n_clusters):                    # 1b-1c
            total = closest_d2.sum()
            if total <= 0:                                     # all points already covered
                probs = np.full(n, 1.0 / n)
            else:
                probs = closest_d2 / total                     # D(x)^2 weighting
            new_c = X[rng.choice(n, p=probs)]
            centroids.append(new_c)
            closest_d2 = np.minimum(closest_d2, _sq_euclidean(X, new_c[None, :])[:, 0])
        return np.array(centroids, dtype=float)

    # ------------------------------------------------------------ main loop
    def fit(self, X: np.ndarray) -> "KMeans":
        X = np.asarray(X, dtype=float)
        if self.n_clusters > X.shape[0]:
            raise ValueError("n_clusters cannot be larger than the number of samples")
        rng = np.random.default_rng(self.random_state)
        dist_fn = _DISTANCES[self.metric]

        if isinstance(self.init, str):
            centroids = (self._init_kmeans_pp(X, rng) if self.init == "kmeans++"
                         else self._init_random(X, rng))
        else:                                               # user-given initial centroids
            centroids = np.array(self.init, dtype=float).copy()
            if centroids.shape != (self.n_clusters, X.shape[1]):
                raise ValueError(f"initial centroids must have shape "
                                 f"({self.n_clusters}, {X.shape[1]}), got {centroids.shape}")
        converged = False
        n_empty_fixes = 0
        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):
            # ASSIGN: each point to its closest centroid
            D = dist_fn(X, centroids)
            labels = D.argmin(axis=1)

            # UPDATE: centroid = mean of its points
            new_centroids = centroids.copy()
            for k in range(self.n_clusters):
                members = X[labels == k]
                if len(members) > 0:
                    new_centroids[k] = members.mean(axis=0)
                else:
                    # Empty cluster: move it to the point that is currently worst represented
                    # (largest distance to its own centroid). Keeps exactly K clusters.
                    far = D[np.arange(len(X)), labels].argmax()
                    new_centroids[k] = X[far]
                    labels[far] = k
                    n_empty_fixes += 1

            # STOP: centroids (almost) did not move
            shift = np.sqrt(((new_centroids - centroids) ** 2).sum(axis=1)).max()
            centroids = new_centroids
            if shift < self.tol:
                converged = True
                break

        # Final assignment with the final centroids
        D = dist_fn(X, centroids)
        labels = D.argmin(axis=1)
        sse = float(_sq_euclidean(X, centroids)[np.arange(len(X)), labels].sum())

        self.labels_ = labels.astype(int)
        self.cluster_centers_ = centroids
        self.inertia_ = sse
        self.n_iter_ = n_iter
        self.extra_info_ = {
            "n_iter": int(n_iter),
            "converged": bool(converged),
            "sse": round(sse, 4),                                     # squared Euclidean
            "objective": round(float(D[np.arange(len(X)), labels].sum()), 4),  # in `metric`
            "n_empty_fixes": int(n_empty_fixes),
        }
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_