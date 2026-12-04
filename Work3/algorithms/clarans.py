"""
CLARANS (Ng & Han, 1994) from scratch.

A randomized search over sets of k medoids. From a random start we try swapping one medoid with a
random non-medoid and move whenever the cost goes down. After max_neighbour failed swaps in a row we
call it a local minimum. This is repeated num_local times and the best result is kept.
"""

import numpy as np


class CLARANS:
    def __init__(self, n_clusters=3, num_local=2, max_neighbour=25, metric="manhattan", random_state=None):
        self.n_clusters = n_clusters
        self.num_local = num_local
        self.max_neighbour = max_neighbour
        self.metric = metric  # "euclidean", "manhattan" or "cosine"
        self.random_state = random_state

    def _prepare(self, X):
        """Computes once what the distance function needs every time: squared norms for euclidean,
        normalised rows for cosine.
        """
        if self.metric == "euclidean":
            return X, (X ** 2).sum(axis=1)
        if self.metric == "cosine":
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            return X / np.where(norms == 0.0, 1.0, norms), norms[:, 0] == 0.0
        return X, None

    def _dist_to_point(self, X, aux, idx):
        if self.metric == "euclidean":
            return np.sqrt(np.maximum(aux + aux[idx] - 2.0 * (X @ X[idx]), 0.0))
        if self.metric == "manhattan":
            return np.abs(X - X[idx]).sum(axis=1)
        d = np.maximum(1.0 - X @ X[idx], 0.0)
        if aux[idx]:  # a zero vector is at distance 0 from other zero vectors and 1 from the rest
            d[aux] = 0.0
        d[idx] = 0.0
        return d

    @staticmethod
    def _nearest_two(D):
        """For every point, the closest medoid and its distance, plus the distance to the second
        closest medoid.
        """
        n, k = D.shape
        if k == 1:
            return np.zeros(n, dtype=int), D[:, 0].copy(), np.full(n, np.inf)
        part = np.argpartition(D, 1, axis=1)
        rows = np.arange(n)
        return part[:, 0], D[rows, part[:, 0]], D[rows, part[:, 1]]

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        n, k = X.shape[0], self.n_clusters
        if k >= n:
            raise ValueError("n_clusters must be smaller than the number of samples")
        X_prep, aux = self._prepare(X)
        rng = np.random.default_rng(self.random_state)

        best_cost, local_costs = np.inf, []
        n_swaps = n_evaluations = 0
        for _ in range(self.num_local):
            medoids = rng.choice(n, size=k, replace=False)
            is_medoid = np.zeros(n, dtype=bool)
            is_medoid[medoids] = True
            D = np.column_stack([self._dist_to_point(X_prep, aux, m) for m in medoids])
            nearest, nearest_d, second_d = self._nearest_two(D)
            cost = float(nearest_d.sum())

            j = 1
            while j <= self.max_neighbour:
                slot = int(rng.integers(k))
                candidate = int(rng.integers(n))
                while is_medoid[candidate]:
                    candidate = int(rng.integers(n))

                #cost after the swap: points of the removed medoid fall back to their second-closest
                d_cand = self._dist_to_point(X_prep, aux, candidate)
                new_cost = float(np.minimum(np.where(nearest == slot, second_d, nearest_d), d_cand).sum())
                n_evaluations += 1

                if new_cost < cost - 1e-12:
                    is_medoid[medoids[slot]] = False
                    is_medoid[candidate] = True
                    medoids[slot] = candidate
                    D[:, slot] = d_cand
                    nearest, nearest_d, second_d = self._nearest_two(D)
                    cost = float(nearest_d.sum())
                    n_swaps += 1
                    j = 1
                else:
                    j += 1

            local_costs.append(round(cost, 4))
            if cost < best_cost:
                best_cost, best_medoids, best_labels = cost, medoids.copy(), nearest.copy()

        self.medoid_indices_ = best_medoids.astype(int)
        self.labels_ = best_labels.astype(int)
        self.extra_info_ = {
            "final_cost": round(best_cost, 4),
            "n_swaps": n_swaps,
            "n_evaluations": n_evaluations,
            "local_costs": local_costs,
        }
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_
