"""
PCA from scratch with NumPy. It follows the steps of Section 1.2.1: centre the data, compute
the covariance matrix, get its eigenvectors, keep the top k, project and reconstruct.
"""

import numpy as np


class MyPCA:
    def __init__(self, n_components=None):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape

        self.mean_ = X.mean(axis=0)
        X_centered = X - self.mean_
        self.cov_matrix_ = (X_centered.T @ X_centered) / (n_samples - 1)

        # eigh: the covariance matrix is symmetric, and eigh returns eigenvalues in ascending order
        self.raw_eigenvalues_, self.raw_eigenvectors_ = np.linalg.eigh(self.cov_matrix_)
        order = np.argsort(self.raw_eigenvalues_)[::-1]
        vals = np.maximum(self.raw_eigenvalues_[order], 0.0)
        vecs = self.raw_eigenvectors_[:, order]
        # eigenvector signs are arbitrary: make the largest entry of each one positive
        signs = np.sign(vecs[np.argmax(np.abs(vecs), axis=0), np.arange(n_features)])
        signs[signs == 0] = 1.0

        self.eigenvalues_ = vals
        self.eigenvectors_ = vecs * signs
        self.explained_variance_ratio_ = vals / vals.sum()
        self.cumulative_variance_ratio_ = np.cumsum(self.explained_variance_ratio_)
        self.components_ = self.eigenvectors_[:, :self.n_components or n_features]  #d x k
        return self

    def transform(self, X, n_components=None):
        W = self.components_ if n_components is None else self.eigenvectors_[:, :n_components]
        return (np.asarray(X, dtype=np.float64) - self.mean_) @ W

    def inverse_transform(self, Z):
        return Z @ self.eigenvectors_[:, :Z.shape[1]].T + self.mean_

    def n_components_for_variance(self, threshold=0.90):
        """How many components we need to keep at least `threshold` of the variance."""
        return min(int(np.searchsorted(self.cumulative_variance_ratio_, threshold)) + 1, len(self.eigenvalues_))

    def summary(self, max_dims=10):
        """Text for steps 3-6 of the assignment. Big matrices are cut to their top-left
        max_dims x max_dims block so the output stays readable.
        """
        d = len(self.mean_)
        m = min(d, max_dims)
        note = f" (showing top-left {m}x{m} of {d}x{d}, full saved to CSV)" if m < d else ""
        with np.printoptions(precision=4, suppress=True, linewidth=120, threshold=np.inf):
            return "\n".join([
                f"\n[Step 3] Mean vector (all d={d}):\n{self.mean_}",
                f"\n[Step 4] Covariance matrix ({d}x{d}){note}:\n{self.cov_matrix_[:m, :m]}",
                f"\n[Step 5] Raw eigenvalues (all d={d}, unsorted/eigh order):\n{self.raw_eigenvalues_}",
                f"[Step 5] Raw eigenvectors (columns){note}:\n{self.raw_eigenvectors_[:m, :m]}",
                f"\n[Step 6] Sorted eigenvalues (all d={d}, descending):\n{self.eigenvalues_}",
                f"[Step 6] Explained variance ratio (all d={d}):\n{self.explained_variance_ratio_}",
                f"[Step 6] Cumulative variance ratio (all d={d}):\n{self.cumulative_variance_ratio_}",
                f"[Step 6] Sorted eigenvectors (columns){note}:\n{self.eigenvectors_[:m, :m]}",
            ])
