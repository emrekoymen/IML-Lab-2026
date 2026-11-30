"""
Original Fuzzy C-Means (FCM) clustering algorithm from scratch (NumPy only, no sklearn).

References:
    Bezdek, J. C. (1981). Pattern Recognition with Fuzzy Objective Function
    Algorithms. Plenum Press, New York.
    Bezdek, J. C., Ehrlich, R., & Full, W. (1984). FCM: The fuzzy c-means
    clustering algorithm. Computers & Geosciences, 10(2-3), 191-203.

Objective minimised:
    J_m(U, V) = sum_{i=1}^n sum_{k=1}^C (u_{ik})^m * ||x_i - v_k||_2^2
    subject to u_{ik} in [0, 1] and sum_{k=1}^C u_{ik} = 1 for all i.

Alternating Optimization (AO):
    1. Initialise centers V_0 (or membership matrix U_0 -> V_0).
    2. Repeat for t = 1 .. max_iter:
         a. Update membership matrix U_t given V_{t-1}:
                u_{ik} = 1 / sum_{j=1}^C (d_{ik} / d_{ij})^(2 / (m - 1))
            (if d_{ik} == 0 for one or more centers, split membership equally
            among those coincident centers and 0 elsewhere).
         b. Update cluster centers V_t given U_t:
                v_k = (sum_i u_{ik}^m * x_i) / (sum_i u_{ik}^m)
         c. Check stopping criterion (centers shift, membership shift, or
            objective change <= tol).
    3. Crisp labels for standard evaluation: argmax_k u_{ik}.

Parameters
----------
n_clusters     : C, number of fuzzy clusters.
m              : fuzzifier / fuzzy exponent (> 1.0). As m -> 1+, clustering
                 approaches crisp K-Means; larger m produces fuzzier memberships.
init           : "random_centers" -> C distinct data points chosen at random.
                 "random_u"       -> random row-stochastic membership matrix U_0.
                 "kmeans++"       -> D^2-weighted initial centers.
stop_criterion : "centers"    -> ||V_t - V_{t-1}||_F <= tol (Session 2 Slide 27)
                 "membership" -> max |U_t - U_{t-1}| <= tol (Bezdek 1981)
                 "objective"  -> |J_t - J_{t-1}| <= tol
max_iter       : maximum number of alternating-optimization iterations.
tol            : convergence tolerance epsilon.
random_state   : random seed for reproducibility (runner uses seeds 0..4).

After fit_predict, extra_info_ contains (logged automatically by core/runner.py):
    n_iter, converged, objective, partition_coefficient, partition_entropy, xie_beni
"""

import numpy as np


_VALID_INITS = ("random_centers", "random_u", "kmeans++")
_VALID_STOPS = ("centers", "membership", "objective")


def _sq_euclidean(X: np.ndarray, V: np.ndarray) -> np.ndarray:
    """(n, C) squared Euclidean distance matrix."""
    d2 = (X ** 2).sum(axis=1)[:, None] + (V ** 2).sum(axis=1)[None, :] - 2.0 * (X @ V.T)
    return np.maximum(d2, 0.0)


class FuzzyCMeans:
    def __init__(
        self,
        n_clusters: int = 3,
        m: float = 2.0,
        init: str = "random_centers",
        stop_criterion: str = "centers",
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = None,
    ):
        if n_clusters < 1:
            raise ValueError(f"n_clusters must be >= 1, got {n_clusters}")
        if m <= 1.0:
            raise ValueError(f"m (fuzzifier) must be > 1.0, got {m}")
        if init not in _VALID_INITS:
            raise ValueError(f"init must be one of {_VALID_INITS}, got {init!r}")
        if stop_criterion not in _VALID_STOPS:
            raise ValueError(f"stop_criterion must be one of {_VALID_STOPS}, got {stop_criterion!r}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}")

        self.n_clusters = int(n_clusters)
        self.m = float(m)
        self.init = init
        self.stop_criterion = stop_criterion
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = random_state
        self.extra_info_: dict = {}

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _init_centers_random(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        idx = rng.choice(X.shape[0], size=self.n_clusters, replace=False)
        return X[idx].copy()

    def _init_centers_kmeans_pp(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = X.shape[0]
        centers = [X[rng.integers(n)]]
        closest_d2 = _sq_euclidean(X, centers[0][None, :])[:, 0]
        for _ in range(1, self.n_clusters):
            total = closest_d2.sum()
            probs = np.full(n, 1.0 / n) if total <= 0.0 else closest_d2 / total
            c = X[rng.choice(n, p=probs)]
            centers.append(c)
            closest_d2 = np.minimum(closest_d2, _sq_euclidean(X, c[None, :])[:, 0])
        return np.array(centers, dtype=np.float64)

    def _init_membership_random(self, n: int, rng: np.random.Generator) -> np.ndarray:
        U = rng.random((n, self.n_clusters))
        U = np.maximum(U, 1e-12)
        U /= U.sum(axis=1, keepdims=True)
        return U

    # ------------------------------------------------------------------
    # Alternating Optimization updates (Bezdek 1981)
    # ------------------------------------------------------------------

    def _update_membership(self, D2: np.ndarray) -> np.ndarray:
        """
        Compute U from squared distances D2 (n, C).
        Uses row-min scaling r_{ik} = d_{ik} / min_j d_{ij} >= 1 so that
        r_{ik}^{-2/(m-1)} is in (0, 1] and never overflows even for m close to 1.
        """
        n, c = D2.shape
        if c == 1:
            return np.ones((n, 1), dtype=np.float64)

        D = np.sqrt(D2)
        power = 2.0 / (self.m - 1.0)
        min_d = D.min(axis=1)
        zero_rows = min_d <= 1e-12

        U = np.zeros((n, c), dtype=np.float64)

        # Standard rows (strictly positive distance to all centers)
        nz = ~zero_rows
        if np.any(nz):
            ratios = D[nz] / min_d[nz, None]        # >= 1.0
            weights = np.power(ratios, -power)      # in (0, 1], max per row is 1.0
            U[nz] = weights / weights.sum(axis=1, keepdims=True)

        # Coincident rows (distance ~ 0 to one or more centers)
        if np.any(zero_rows):
            coinc = D[zero_rows] <= 1e-12
            U[zero_rows] = coinc / coinc.sum(axis=1, keepdims=True)

        return U

    def _update_centers(self, X: np.ndarray, U: np.ndarray) -> np.ndarray:
        """Compute cluster centers V (C, d) from membership matrix U (n, C)."""
        Um = np.power(U, self.m)
        denom = np.maximum(Um.sum(axis=0), 1e-12)
        return (Um.T @ X) / denom[:, None]

    # ------------------------------------------------------------------
    # Soft-partition validity indices (Session 3 Slide 14)
    # ------------------------------------------------------------------

    @staticmethod
    def _fuzzy_indices(U: np.ndarray, V: np.ndarray, D2: np.ndarray, m: float) -> dict:
        n, c = U.shape
        objective = float((np.power(U, m) * D2).sum())
        pc = float((U ** 2).sum() / n)

        # Partition Entropy: - (1/n) sum u_{ik} ln(u_{ik}), with 0 ln 0 = 0
        U_pos = np.where(U > 1e-15, U, 1.0)
        pe = float(-(np.where(U > 1e-15, U * np.log(U_pos), 0.0)).sum() / n)

        # Xie-Beni index: (sum u_{ik}^2 ||x_i - v_k||^2) / (n * min_{t != s} ||v_t - v_s||^2)
        xb = None
        if c >= 2:
            center_d2 = _sq_euclidean(V, V)
            np.fill_diagonal(center_d2, np.inf)
            min_sep = float(center_d2.min())
            if min_sep > 1e-12:
                num = float(((U ** 2) * D2).sum())
                xb = round(num / (n * min_sep), 4)

        return {
            "objective": round(objective, 4),
            "partition_coefficient": round(pc, 4),
            "partition_entropy": round(pe, 4),
            "xie_beni": xb,
        }

    # ------------------------------------------------------------------
    # Fit / Predict
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray) -> "FuzzyCMeans":
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        if self.n_clusters > n:
            raise ValueError(f"n_clusters ({self.n_clusters}) cannot exceed n_samples ({n})")

        rng = np.random.default_rng(self.random_state)

        # Step 1: Initialisation
        if self.init == "random_u":
            U_prev = self._init_membership_random(n, rng)
            V = self._update_centers(X, U_prev)
            prev_obj = float((np.power(U_prev, self.m) * _sq_euclidean(X, V)).sum())
        elif self.init == "kmeans++":
            V = self._init_centers_kmeans_pp(X, rng)
            U_prev = None
            prev_obj = None
        else:  # random_centers
            V = self._init_centers_random(X, rng)
            U_prev = None
            prev_obj = None

        converged = False
        n_iter = 0

        # Step 2: Alternating Optimization
        for n_iter in range(1, self.max_iter + 1):
            V_prev = V

            D2 = _sq_euclidean(X, V)
            U = self._update_membership(D2)
            V = self._update_centers(X, U)

            if self.stop_criterion == "centers":
                delta = float(np.linalg.norm(V - V_prev))
            elif self.stop_criterion == "membership":
                delta = np.inf if U_prev is None else float(np.abs(U - U_prev).max())
            else:  # objective
                curr_obj = float((np.power(U, self.m) * _sq_euclidean(X, V)).sum())
                delta = np.inf if prev_obj is None else abs(curr_obj - prev_obj)
                prev_obj = curr_obj

            U_prev = U
            if delta <= self.tol:
                converged = True
                break

        # Final membership & validity indices at converged centers
        D2 = _sq_euclidean(X, V)
        U = self._update_membership(D2)
        indices = self._fuzzy_indices(U, V, D2, self.m)

        self.U_ = U
        self.cluster_centers_ = V
        self.labels_ = U.argmax(axis=1).astype(int)
        self.n_iter_ = n_iter
        self.objective_ = indices["objective"]
        self.extra_info_ = {
            "n_iter": int(n_iter),
            "converged": bool(converged),
            **indices,
        }
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_
