"""
Principal Component Analysis (PCA) implemented from scratch using NumPy only.

Follows Steps 3–9 of Section 1.2.1:
  - Step 3: Mean vector & centering
  - Step 4: Sample covariance matrix
  - Step 5: Eigenvalues & eigenvectors (np.linalg.eigh)
  - Step 6: Sort descending and build d x k projection matrix (columns = eigenvectors)
  - Step 7: Project data onto the new subspace
  - Step 9: Reconstruct data and compute reconstruction error
"""

import numpy as np


class MyPCA:
    def __init__(self, n_components: int | None = None):
        self.n_components = n_components

    @staticmethod
    def _validate_k(k: int | None, n_features: int) -> int:
        if k is None:
            return n_features
        if not isinstance(k, (int, np.integer)) or k < 1 or k > n_features:
            raise ValueError(f"n_components must be in [1, {n_features}], got {k}")
        return int(k)

    def fit(self, X: np.ndarray, verbose: bool = False) -> "MyPCA":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 2:
            raise ValueError(f"Expected 2D array with >= 2 samples, got shape {X.shape}")
        n_samples, n_features = X.shape
        k = self._validate_k(self.n_components, n_features)

        # Step 3: mean vector and centered data
        self.mean_ = X.mean(axis=0)
        X_centered = X - self.mean_

        # Step 4: sample covariance matrix (d x d)
        self.cov_matrix_ = (X_centered.T @ X_centered) / (n_samples - 1)

        # Step 5: eigendecomposition of symmetric covariance matrix
        raw_vals, raw_vecs = np.linalg.eigh(self.cov_matrix_)
        self.raw_eigenvalues_ = raw_vals
        self.raw_eigenvectors_ = raw_vecs

        # Step 6: sort descending by eigenvalue & fix eigenvector signs deterministically
        order = np.argsort(raw_vals)[::-1]
        vals = np.maximum(raw_vals[order], 0.0)
        vecs = raw_vecs[:, order]
        signs = np.sign(vecs[np.argmax(np.abs(vecs), axis=0), np.arange(n_features)])
        signs[signs == 0] = 1.0
        vecs = vecs * signs

        self.eigenvalues_ = vals
        self.eigenvectors_ = vecs
        total_var = vals.sum()
        self.explained_variance_ratio_ = vals / total_var if total_var > 0 else np.zeros_like(vals)
        self.cumulative_variance_ratio_ = np.cumsum(self.explained_variance_ratio_)
        self.components_ = vecs[:, :k]  # d x k matrix, each column is an eigenvector

        if verbose:
            self.print_summary()
        return self

    def transform(self, X: np.ndarray, n_components: int | None = None) -> np.ndarray:
        """Step 7: project samples onto the top-k principal components."""
        X = np.asarray(X, dtype=np.float64)
        if n_components is None:
            W = self.components_
        else:
            k = self._validate_k(n_components, self.eigenvectors_.shape[1])
            W = self.eigenvectors_[:, :k]
        return (X - self.mean_) @ W

    def fit_transform(self, X: np.ndarray, verbose: bool = False) -> np.ndarray:
        return self.fit(X, verbose=verbose).transform(X)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Step 9: reconstruct samples from k-dimensional subspace back to original space."""
        Z = np.asarray(Z, dtype=np.float64)
        k = self._validate_k(Z.shape[1], self.eigenvectors_.shape[1])
        return Z @ self.eigenvectors_[:, :k].T + self.mean_

    def reconstruction_error(self, X: np.ndarray, n_components: int | None = None) -> dict:
        """Compute MSE, RMSE, and relative Frobenius squared error for a given k."""
        X = np.asarray(X, dtype=np.float64)
        X_hat = self.inverse_transform(self.transform(X, n_components=n_components))
        diff = X - X_hat
        mse = float(np.mean(diff ** 2))
        total_ss = float(np.sum((X - self.mean_) ** 2))
        rel_err = float(np.sum(diff ** 2) / total_ss) if total_ss > 0 else 0.0
        return {"mse": mse, "rmse": float(np.sqrt(mse)), "relative_error": rel_err}

    def n_components_for_variance(self, threshold: float = 0.90) -> int:
        """Smallest number of components reaching the target cumulative variance ratio."""
        idx = int(np.searchsorted(self.cumulative_variance_ratio_, threshold))
        return min(idx + 1, len(self.eigenvalues_))

    def print_summary(self, max_dims: int | None = 10) -> None:
        """Print Steps 3–6 outputs (full 1D vectors; 2D matrices bounded by max_dims)."""
        d = len(self.mean_)
        m = d if max_dims is None else min(d, max_dims)
        mat_note = f" (showing top-left {m}x{m} of {d}x{d}; full saved to CSV)" if m < d else ""
        with np.printoptions(precision=4, suppress=True, linewidth=120, threshold=np.inf):
            print(f"\n[Step 3] Mean vector (all d={d}):\n{self.mean_}")
            print(f"\n[Step 4] Covariance matrix ({d}x{d}){mat_note}:\n{self.cov_matrix_[:m, :m]}")
            print(f"\n[Step 5] Raw eigenvalues (all d={d}, unsorted/eigh order):\n{self.raw_eigenvalues_}")
            print(f"[Step 5] Raw eigenvectors (columns){mat_note}:\n{self.raw_eigenvectors_[:m, :m]}")
            print(f"\n[Step 6] Sorted eigenvalues (all d={d}, descending):\n{self.eigenvalues_}")
            print(f"[Step 6] Explained variance ratio (all d={d}):\n{self.explained_variance_ratio_}")
            print(f"[Step 6] Cumulative variance ratio (all d={d}):\n{self.cumulative_variance_ratio_}")
            print(f"[Step 6] Sorted eigenvectors (columns){mat_note}:\n{self.eigenvectors_[:m, :m]}")
