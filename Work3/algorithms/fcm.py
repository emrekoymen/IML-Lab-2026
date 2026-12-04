"""
Fuzzy C-Means (Bezdek, 1981) from scratch.

Every point gets a membership in each cluster instead of a single label. We alternate between
updating the memberships and the centres until the change is below tol, and the final label of a
point is the cluster it belongs to most. m is the fuzzifier, the closer it is to 1 the closer FCM
gets to plain K-Means.

init can be "random_centers", "random_u" or "kmeans++".
stop_criterion can be "centers", "membership" or "objective".
"""

import numpy as np

from algorithms.kmeans import kmeans_pp, sq_euclidean


class FuzzyCMeans:
    def __init__(self, n_clusters=3, m=2.0, init="random_centers", stop_criterion="centers",
                 max_iter=300, tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.m = m
        self.init = init
        self.stop_criterion = stop_criterion
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _objective(self, U, D2):
        return float((np.power(U, self.m) * D2).sum())

    def _update_membership(self, D2):
        n, c = D2.shape
        if c == 1:
            return np.ones((n, 1))
        D = np.sqrt(D2)
        min_d = D.min(axis=1)
        zero = min_d <= 1e-12
        U = np.zeros((n, c))

        #dividing by the row minimum keeps the ratios >= 1, so the power never overflows
        ratios = D[~zero] / min_d[~zero, None]
        weights = np.power(ratios, -2.0 / (self.m - 1.0))
        U[~zero] = weights / weights.sum(axis=1, keepdims=True)

        #a point lying on one or more centres is shared equally between those centres
        on_center = D[zero] <= 1e-12
        U[zero] = on_center / on_center.sum(axis=1, keepdims=True)
        return U

    def _update_centers(self, X, U):
        Um = np.power(U, self.m)
        return (Um.T @ X) / np.maximum(Um.sum(axis=0), 1e-12)[:, None]

    def _validity_indices(self, U, V, D2):
        """Partition coefficient, partition entropy and Xie-Beni of the final fuzzy partition."""
        n = U.shape[0]
        pc = float((U ** 2).sum() / n)
        pe = float(-(np.where(U > 1e-15, U * np.log(np.where(U > 1e-15, U, 1.0)), 0.0)).sum() / n)
        xb = None
        if U.shape[1] >= 2:
            center_d2 = sq_euclidean(V, V)
            np.fill_diagonal(center_d2, np.inf)
            min_sep = float(center_d2.min())
            if min_sep > 1e-12:
                xb = round(float(((U ** 2) * D2).sum()) / (n * min_sep), 4)
        return {
            "objective": round(self._objective(U, D2), 4),
            "partition_coefficient": round(pc, 4),
            "partition_entropy": round(pe, 4),
            "xie_beni": xb,
        }

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        rng = np.random.default_rng(self.random_state)

        U_prev = prev_obj = None
        if self.init == "random_u":
            U_prev = np.maximum(rng.random((n, self.n_clusters)), 1e-12)
            U_prev /= U_prev.sum(axis=1, keepdims=True)
            V = self._update_centers(X, U_prev)
            prev_obj = self._objective(U_prev, sq_euclidean(X, V))
        elif self.init == "kmeans++":
            V = kmeans_pp(X, self.n_clusters, rng)
        else:
            V = X[rng.choice(n, size=self.n_clusters, replace=False)].copy()

        converged = False
        for n_iter in range(1, self.max_iter + 1):
            V_prev = V
            U = self._update_membership(sq_euclidean(X, V))
            V = self._update_centers(X, U)

            if self.stop_criterion == "centers":
                delta = float(np.linalg.norm(V - V_prev))
            elif self.stop_criterion == "membership":
                delta = np.inf if U_prev is None else float(np.abs(U - U_prev).max())
            else:
                obj = self._objective(U, sq_euclidean(X, V))
                delta = np.inf if prev_obj is None else abs(obj - prev_obj)
                prev_obj = obj
            U_prev = U
            if delta <= self.tol:
                converged = True
                break

        D2 = sq_euclidean(X, V)
        self.U_ = self._update_membership(D2)
        self.cluster_centers_ = V
        self.labels_ = self.U_.argmax(axis=1).astype(int)
        self.extra_info_ = {"n_iter": n_iter, "converged": converged, **self._validity_indices(self.U_, V, D2)}
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_
