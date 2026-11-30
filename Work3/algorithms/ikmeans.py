"""
Improved K-Means (IKM) — G-Means from scratch.

Hamerly, G. & Elkan, C. (2003). "Learning the k in k-means". NIPS 16.

Idea
----
K-Means needs K in advance. G-Means learns K by assuming that a good cluster is
(approximately) Gaussian. It starts with few centres and keeps splitting every cluster
whose points do NOT look Gaussian, until all clusters pass the test.

Algorithm (paper, Fig. 1)
-------------------------
1. Start with a small set of centres C (k_init; k_init = 1 -> the mean of X).
2. C <- KMeans(C, X)                                    (Lloyd iterations from C)
3. For every centre c_j with its points X_j:
     a. split c_j into two children c_1, c_2 = c_j ± m, where
        m = s * sqrt(2*lambda/pi), s = first principal component of X_j and
        lambda its eigenvalue (the paper's deterministic split), then run
        2-means on X_j starting from (c_1, c_2).
     b. v = c_1 - c_2. Project the points onto v:  x' = <x - c_j, v> / ||v||^2
        (this 1-D projection is where two merged clusters would show two bumps).
     c. Standardise x' (mean 0, std 1) and run the Anderson-Darling normality test.
        If H0 "x' is Gaussian" is rejected at level alpha -> replace c_j by (c_1, c_2);
        otherwise keep c_j.
4. If at least one centre was split, go back to 2; otherwise stop.

Anderson-Darling details
------------------------
- The A^2 statistic is computed with scipy.stats.anderson .
- Because mean and variance are estimated from the data, the paper uses the corrected
  statistic  A*^2 = A^2 * (1 + 4/n - 25/n^2)  (Stephens, 1974).
- The p-value of A*^2 is computed with Stephens' closed-form approximations (D'Agostino &
  Stephens, 1986, case 3). This works for any alpha, including the paper's alpha = 0.0001
  (critical value 1.8692), which scipy's tables do not cover.

Safeguards (needed on our one-hot encoded data, where projections are rarely Gaussian)
-----------------------------------------------------------------------------------------
- k_max            : hard upper bound on the number of clusters.
- min_split_size   : clusters with fewer points are never tested/split (the AD test is
                     unreliable on very small samples and the split would be meaningless).

Randomness
----------
With k_init = 1 the algorithm is deterministic (the split uses the principal component).
With k_init > 1 the initial centres are chosen with k-means++ seeding, so random_state
matters. Seeds are still passed by the runner for both cases (TEAM_GUIDE rule 5).

After fit_predict, extra_info_ contains:
    k_found, k_history, n_rounds, n_tests, n_splits, hit_k_max, sse
"""

import math

import numpy as np
from scipy.stats import anderson

from algorithms.kmeans import _sq_euclidean


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lloyd(X: np.ndarray, centers: np.ndarray, max_iter: int, tol: float):
    """Standard K-Means iterations (assign to nearest centre, centre = mean) starting
    from the given centres. Empty clusters are removed. Returns (centers, labels)."""
    centers = np.array(centers, dtype=float)
    for _ in range(max_iter):
        labels = _sq_euclidean(X, centers).argmin(axis=1)
        keep = [k for k in range(len(centers)) if np.any(labels == k)]
        new_centers = np.array([X[labels == k].mean(axis=0) for k in keep])
        moved = (len(keep) != len(centers) or
                 np.sqrt(((new_centers - centers[keep]) ** 2).sum(axis=1)).max() >= tol)
        centers = new_centers
        if not moved:
            break
    labels = _sq_euclidean(X, centers).argmin(axis=1)
    return centers, labels


def _anderson_pvalue(a2_star: float) -> float:
    """p-value of the corrected Anderson-Darling statistic A*^2 for a normal distribution
    with estimated mean and variance (Stephens / D'Agostino & Stephens 1986, case 3)."""
    a = a2_star
    if a >= 0.6:
        p = math.exp(1.2937 - 5.709 * a + 0.0186 * a ** 2)
    elif a >= 0.34:
        p = math.exp(0.9177 - 4.279 * a - 1.38 * a ** 2)
    elif a >= 0.2:
        p = 1.0 - math.exp(-8.318 + 42.796 * a - 59.938 * a ** 2)
    else:
        p = 1.0 - math.exp(-13.436 + 101.14 * a - 223.73 * a ** 2)
    return min(max(p, 0.0), 1.0)


def _kmeans_pp_centers(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ seeding (D^2 weighting) for k_init > 1."""
    n = X.shape[0]
    centers = [X[rng.integers(n)]]
    d2 = _sq_euclidean(X, centers[0][None, :])[:, 0]
    for _ in range(1, k):
        probs = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
        c = X[rng.choice(n, p=probs)]
        centers.append(c)
        d2 = np.minimum(d2, _sq_euclidean(X, c[None, :])[:, 0])
    return np.array(centers, dtype=float)


# ---------------------------------------------------------------------------
# G-Means
# ---------------------------------------------------------------------------

class GMeans:
    def __init__(
        self,
        alpha: float = 0.0001,
        k_init: int = 1,
        k_max: int = 30,
        min_split_size: int = 25,
        max_rounds: int = 50,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = None,
    ):
        """
        alpha          : significance level of the Anderson-Darling test. SMALLER alpha ->
                         harder to reject Gaussianity -> FEWER splits -> smaller K.
                         The paper recommends 0.0001.
        k_init         : number of starting centres (1 = start from the global mean).
        k_max          : maximum number of clusters allowed.
        min_split_size : clusters smaller than this are not tested (kept as they are).
        max_rounds     : maximum number of test-and-split rounds.
        max_iter, tol  : Lloyd iterations / convergence tolerance of the inner K-Means.
        random_state   : seed (only used when k_init > 1).
        """
        self.alpha = alpha
        self.k_init = k_init
        self.k_max = k_max
        self.min_split_size = min_split_size
        self.max_rounds = max_rounds
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.extra_info_: dict = {}

    # ------------------------------------------------------------ one cluster
    def _split_and_test(self, Xj: np.ndarray, c: np.ndarray):
        """Steps 3a-3c for one cluster. Returns (should_split, child_centers)."""
        # 3a. principal component of X_j -> deterministic initial children c ± m
        cov = np.cov(Xj, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(np.atleast_2d(cov))
        lam, s = eigvals[-1], eigvecs[:, -1]            # largest eigenvalue / vector
        if lam <= 1e-12:                                # all points identical
            return False, None
        m = s * math.sqrt(2.0 * lam / math.pi)
        children, child_labels = _lloyd(Xj, np.stack([c + m, c - m]), self.max_iter, self.tol)
        if len(children) < 2:                           # 2-means collapsed to one centre
            return False, None

        # 3b. project onto v = c1 - c2
        v = children[0] - children[1]
        vv = float(v @ v)
        if vv <= 1e-12:
            return False, None
        proj = (Xj - c) @ v / vv

        # 3c. standardise + Anderson-Darling with the small-sample correction
        std = proj.std()
        if std <= 1e-12:
            return False, None
        z = (proj - proj.mean()) / std
        n = len(z)
        a2 = float(anderson(z, dist="norm", method="interpolate").statistic)
        a2_star = a2 * (1.0 + 4.0 / n - 25.0 / n ** 2)
        p_value = _anderson_pvalue(a2_star)
        return p_value < self.alpha, children

    # ------------------------------------------------------------ main loop
    def fit(self, X: np.ndarray) -> "GMeans":
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)

        # Step 1: initial centres
        if self.k_init <= 1:
            centers = X.mean(axis=0, keepdims=True)
        else:
            centers = _kmeans_pp_centers(X, self.k_init, rng)

        # Step 2: K-Means from those centres
        centers, labels = _lloyd(X, centers, self.max_iter, self.tol)
        k_history = [len(centers)]
        n_tests = n_splits = 0
        hit_k_max = False
        n_rounds = 0

        for n_rounds in range(1, self.max_rounds + 1):
            new_centers = []
            split_happened = False
            for j, c in enumerate(centers):
                Xj = X[labels == j]
                # how many centres we would have if we split this one (others unchanged)
                remaining = len(centers) - j - 1
                can_grow = len(new_centers) + 2 + remaining <= self.k_max
                if len(Xj) < self.min_split_size or not can_grow:
                    if not can_grow:
                        hit_k_max = True
                    new_centers.append(c)
                    continue
                n_tests += 1
                split, children = self._split_and_test(Xj, c)    # Step 3
                if split:
                    new_centers.extend(children)
                    n_splits += 1
                    split_happened = True
                else:
                    new_centers.append(c)

            if not split_happened:                               # Step 4: all Gaussian
                break
            centers, labels = _lloyd(X, np.array(new_centers), self.max_iter, self.tol)
            k_history.append(len(centers))

        sse = float(_sq_euclidean(X, centers)[np.arange(len(X)), labels].sum())
        self.labels_ = labels.astype(int)
        self.cluster_centers_ = centers
        self.n_clusters_ = len(centers)
        self.extra_info_ = {
            "k_found": int(len(centers)),
            "k_history": [int(k) for k in k_history],
            "n_rounds": int(n_rounds),
            "n_tests": int(n_tests),
            "n_splits": int(n_splits),
            "hit_k_max": bool(hit_k_max),
            "sse": round(sse, 4),
        }
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_