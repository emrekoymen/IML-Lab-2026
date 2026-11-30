"""
CLARANS (Clustering Large Applications based upon RANdomized Search) from scratch
(NumPy only, no sklearn).

Reference:
    Ng, R. T., & Han, J. (1994). Efficient and Effective Clustering Methods for
    Spatial Data Mining. VLDB, pp. 144-155.
    Ng, R. T., & Han, J. (2002). CLARANS: A Method for Clustering Objects for
    Spatial Data Mining. IEEE TKDE, 14(5), 1003-1016.

Algorithm:
    Search space is a graph G_{n, k} where each node is a set of k medoid indices.
    Two nodes are neighbours iff they differ in exactly one medoid (swapping one
    current medoid with one non-medoid).

    1. best_cost = +inf
    2. For i = 1 .. num_local:
         a. Pick a random node `current` (k distinct data points as initial medoids).
         b. j = 1
         c. While j <= max_neighbour:
              - Pick a random neighbour S by replacing one random medoid in
                `current` with one random non-medoid.
              - If cost(S) < cost(current):
                    current = S
                    j = 1                  # restart local neighbourhood search
                Else:
                    j += 1
         d. If cost(current) < best_cost:
              best_cost = cost(current)
              best_medoids = current
    3. Return cluster assignments to the nearest medoid in best_medoids.

Parameters
----------
n_clusters    : k, number of medoids / clusters.
num_local     : number of local minima to search (restarts). Ng & Han suggest 2.
max_neighbour : max number of random neighbours examined at each node before
                declaring a local minimum.
metric        : dissimilarity measure between data points and medoids:
                - "euclidean" : L2 distance ||x - y||_2
                - "manhattan" : L1 distance ||x - y||_1 (classical K-Medoids; robust to outliers)
                - "cosine"    : 1 - (x . y) / (||x|| ||y||) (suited to high-dim OHE data)
random_state  : random seed for reproducibility (runner uses seeds 0..4).

After fit_predict, extra_info_ contains (logged automatically by core/runner.py):
    final_cost, n_swaps, n_evaluations, local_costs
"""

import numpy as np


_VALID_METRICS = ("euclidean", "manhattan", "cosine")


class CLARANS:
    def __init__(
        self,
        n_clusters: int = 3,
        num_local: int = 2,
        max_neighbour: int = 25,
        metric: str = "manhattan",
        random_state: int | None = None,
    ):
        if n_clusters < 1:
            raise ValueError(f"n_clusters must be >= 1, got {n_clusters}")
        if num_local < 1:
            raise ValueError(f"num_local must be >= 1, got {num_local}")
        if max_neighbour < 1:
            raise ValueError(f"max_neighbour must be >= 1, got {max_neighbour}")
        if metric not in _VALID_METRICS:
            raise ValueError(f"metric must be one of {_VALID_METRICS}, got {metric!r}")

        self.n_clusters = int(n_clusters)
        self.num_local = int(num_local)
        self.max_neighbour = int(max_neighbour)
        self.metric = metric
        self.random_state = random_state
        self.extra_info_: dict = {}

    # ------------------------------------------------------------------
    # Distance helpers (O(n * d) per candidate medoid, O(n * k) memory)
    # ------------------------------------------------------------------

    def _prepare_data(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Precompute auxiliary arrays to accelerate repeated 1-to-N distances."""
        X = np.asarray(X, dtype=np.float64)
        if self.metric == "euclidean":
            aux = (X ** 2).sum(axis=1)
            return X, aux
        if self.metric == "cosine":
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            zero_mask = norms[:, 0] == 0.0
            safe_norms = np.where(norms == 0.0, 1.0, norms)
            X_unit = X / safe_norms
            return X_unit, zero_mask
        return X, None

    def _dist_to_point(self, X_prep: np.ndarray, aux, idx: int) -> np.ndarray:
        """Return 1D array of distances from all n points to point `idx`."""
        if self.metric == "euclidean":
            x = X_prep[idx]
            d2 = aux + aux[idx] - 2.0 * (X_prep @ x)
            return np.sqrt(np.maximum(d2, 0.0))
        if self.metric == "manhattan":
            return np.abs(X_prep - X_prep[idx]).sum(axis=1)
        # cosine
        sim = X_prep @ X_prep[idx]
        d = np.maximum(1.0 - sim, 0.0)
        if aux[idx]:
            d = np.where(aux, 0.0, 1.0)
        elif np.any(aux):
            d = np.where(aux, 1.0, d)
        d[idx] = 0.0
        return d

    def _dist_to_medoids(self, X_prep: np.ndarray, aux, medoids: np.ndarray) -> np.ndarray:
        """Return (n, k) distance matrix from all n points to the k medoids."""
        return np.column_stack([self._dist_to_point(X_prep, aux, int(m)) for m in medoids])

    @staticmethod
    def _nearest_two(D: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """From (n, k) distance matrix return (nearest_slot, nearest_dist, second_dist)."""
        n, k = D.shape
        if k == 1:
            return np.zeros(n, dtype=int), D[:, 0].copy(), np.full(n, np.inf)
        part = np.argpartition(D, 1, axis=1)
        rows = np.arange(n)
        nearest_slot = part[:, 0]
        second_slot = part[:, 1]
        nearest_dist = D[rows, nearest_slot]
        second_dist = D[rows, second_slot]
        return nearest_slot, nearest_dist, second_dist

    # ------------------------------------------------------------------
    # Fit / Predict
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray) -> "CLARANS":
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        k = self.n_clusters
        if k > n:
            raise ValueError(f"n_clusters ({k}) cannot exceed n_samples ({n})")

        X_prep, aux = self._prepare_data(X)
        rng = np.random.default_rng(self.random_state)

        best_cost = np.inf
        best_medoids = None
        best_labels = None
        local_costs: list[float] = []
        total_swaps = 0
        total_evaluations = 0

        # Edge case: every point is its own medoid
        if k == n:
            self.medoid_indices_ = np.arange(n, dtype=int)
            self.medoids_ = X.copy()
            self.labels_ = np.arange(n, dtype=int)
            self.cost_ = 0.0
            self.extra_info_ = {
                "final_cost": 0.0,
                "n_swaps": 0,
                "n_evaluations": 0,
                "local_costs": [0.0],
            }
            return self

        for _ in range(self.num_local):
            # Step 2a: random starting node (k distinct medoids)
            medoids = rng.choice(n, size=k, replace=False)
            in_medoids = np.zeros(n, dtype=bool)
            in_medoids[medoids] = True

            D = self._dist_to_medoids(X_prep, aux, medoids)
            nearest_slot, nearest_dist, second_dist = self._nearest_two(D)
            current_cost = float(nearest_dist.sum())

            # Step 2b-2c: randomized local search
            j = 1
            while j <= self.max_neighbour:
                # Choose a random medoid slot to swap out and a random non-medoid to swap in
                slot = int(rng.integers(k))
                candidate = int(rng.integers(n))
                while in_medoids[candidate]:
                    candidate = int(rng.integers(n))

                d_cand = self._dist_to_point(X_prep, aux, candidate)
                base_dist = np.where(nearest_slot == slot, second_dist, nearest_dist)
                new_cost = float(np.minimum(base_dist, d_cand).sum())
                total_evaluations += 1

                if new_cost < current_cost - 1e-12:
                    # Accept swap and restart neighbourhood counter
                    old_medoid = int(medoids[slot])
                    in_medoids[old_medoid] = False
                    in_medoids[candidate] = True
                    medoids[slot] = candidate

                    D[:, slot] = d_cand
                    nearest_slot, nearest_dist, second_dist = self._nearest_two(D)
                    current_cost = float(nearest_dist.sum())
                    total_swaps += 1
                    j = 1
                else:
                    j += 1

            local_costs.append(round(current_cost, 4))
            if current_cost < best_cost:
                best_cost = current_cost
                best_medoids = medoids.copy()
                best_labels = nearest_slot.copy()

        self.medoid_indices_ = best_medoids.astype(int)
        self.medoids_ = X[self.medoid_indices_].copy()
        self.labels_ = best_labels.astype(int)
        self.cost_ = float(best_cost)
        self.extra_info_ = {
            "final_cost": round(float(best_cost), 4),
            "n_swaps": int(total_swaps),
            "n_evaluations": int(total_evaluations),
            "local_costs": local_costs,
        }
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_
