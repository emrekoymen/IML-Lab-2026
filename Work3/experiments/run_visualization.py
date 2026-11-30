"""
PCA (from scratch) + Slide 12 sklearn PCA variants + Isomap analysis — Section 1.2.

Runs across all 3 datasets (glass, hypothyroid, soybean):
  1. PCA 9-step pipeline (MyPCA, NumPy only): console logs, original plots,
     scree/variance plots, 2D/3D projections, loadings, reconstruction error.
  2. Slide 12 comparison: MyPCA vs sklearn PCA, IncrementalPCA, KernelPCA.
  3. Isomap (sklearn): n_neighbors sweep, 2D/3D embeddings, PCA vs Isomap plots.

Outputs → results/pca/<dataset>/ and results/isomap/<dataset>/
"""

import contextlib
import io
import json
import sys
import time
import tracemalloc
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.decomposition import IncrementalPCA, KernelPCA, PCA as SklearnPCA
from sklearn.manifold import Isomap, trustworthiness

from algorithms.pca import MyPCA
from core.plotting import SAVE_KWARGS  # also applies shared rcParams
from core.preprocessing import load_preprocessed

DATASETS = ["glass", "hypothyroid", "soybean"]
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
NUM_COUNTS = {"glass": 9, "hypothyroid": 6, "soybean": 0}  # numeric cols come first in X
ISOMAP_NEIGHBORS = [5, 10, 15, 20, 30, 50]
OHE_BOUNDS_TOL = 1e-9


# ---------------------------------------------------------------------------
# Plotting & measurement helpers
# ---------------------------------------------------------------------------

def _class_palette(y: np.ndarray) -> tuple[list, dict]:
    classes = sorted(np.unique(y))
    cmap = plt.get_cmap("tab10" if len(classes) <= 10 else "tab20")
    return classes, {c: cmap(i / max(len(classes) - 1, 1)) for i, c in enumerate(classes)}


def _scatter_2d(ax, Z: np.ndarray, y: np.ndarray, xlabel: str, ylabel: str,
                title: str, show_legend: bool = True) -> None:
    classes, colors = _class_palette(y)
    for c in classes:
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], s=18, alpha=0.7, color=colors[c], label=c)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if show_legend:
        ncol = 1 if len(classes) <= 10 else 2
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5),
                  frameon=True, markerscale=1.2, ncol=ncol)


def _save_2d(Z: np.ndarray, y: np.ndarray, xlabel: str, ylabel: str,
             title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5))
    _scatter_2d(ax, Z, y, xlabel, ylabel, title)
    plt.tight_layout()
    plt.savefig(path, **SAVE_KWARGS)
    plt.close(fig)


def _save_3d(Z: np.ndarray, y: np.ndarray, axes_labels: tuple[str, str, str],
             title: str, path: Path) -> None:
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    classes, colors = _class_palette(y)
    for c in classes:
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], Z[m, 2], s=14, alpha=0.65, color=colors[c], label=c)
    ax.set_xlabel(axes_labels[0])
    ax.set_ylabel(axes_labels[1])
    ax.set_zlabel(axes_labels[2])
    ax.set_title(title)
    ncol = 1 if len(classes) <= 10 else 2
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.08, 0.5), ncol=ncol)
    plt.tight_layout()
    plt.savefig(path, **SAVE_KWARGS)
    plt.close(fig)


def _time_and_mem(fn):
    tracemalloc.start()
    t0 = time.perf_counter()
    res = fn()
    dt = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return res, round(dt, 4), round(peak / 1024 ** 2, 3)


def _align_signs(Z_ref: np.ndarray, Z_other: np.ndarray) -> np.ndarray:
    signs = np.sign(np.sum(Z_ref * Z_other, axis=0))
    signs[signs == 0] = 1.0
    return Z_other * signs


# ---------------------------------------------------------------------------
# 1. PCA 9-step pipeline
# ---------------------------------------------------------------------------

def run_pca_analysis(dataset: str, X: np.ndarray, y_true: np.ndarray, meta: dict) -> MyPCA:
    out_dir = RESULTS_DIR / "pca" / dataset
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    n_samples, d = X.shape
    feat_names = meta["feature_names"]
    n_num = NUM_COUNTS[dataset]

    # Steps 1, 3–7: fit MyPCA, project, and print/save console outputs (§1.2.1 & §1.2.2)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print(f"=== PCA Analysis: {dataset} ({n_samples} x {d}) ===")
        with np.printoptions(precision=4, suppress=True, linewidth=120):
            print(f"\n[Step 1] Original matrix X preview (first 3 rows x {min(d, 8)} cols):\n{X[:3, :8]}")
        pca = MyPCA().fit(X, verbose=True)
        Z_full = pca.transform(X)
        with np.printoptions(precision=4, suppress=True, linewidth=120):
            print(f"\n[Step 7] Transformed matrix Z preview (first 3 rows x {min(d, 5)} PCs):\n{Z_full[:3, :5]}")
    log_text = buf.getvalue()
    print(log_text)

    # Variance thresholds + Kaiser criterion
    thresholds = {
        "k_80": pca.n_components_for_variance(0.80),
        "k_85": pca.n_components_for_variance(0.85),
        "k_90": pca.n_components_for_variance(0.90),
        "k_95": pca.n_components_for_variance(0.95),
        "k_kaiser": int(np.sum(pca.eigenvalues_ > pca.eigenvalues_.mean())),
        "n_features": d,
    }
    (out_dir / "variance_thresholds.json").write_text(json.dumps(thresholds, indent=2))
    (out_dir / "pca_console_output.txt").write_text(
        log_text + f"\nVariance thresholds: {json.dumps(thresholds)}\n"
    )

    # Save full covariance matrix, eigenpairs, and projected coordinates
    pd.DataFrame(pca.cov_matrix_, index=feat_names, columns=feat_names).to_csv(
        out_dir / "covariance_matrix.csv"
    )
    pd.DataFrame({
        "component": np.arange(1, d + 1),
        "eigenvalue": pca.eigenvalues_,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_variance_ratio": pca.cumulative_variance_ratio_,
    }).to_csv(out_dir / "eigenvalues.csv", index=False)
    pd.DataFrame(
        pca.eigenvectors_, index=feat_names, columns=[f"PC{i}" for i in range(1, d + 1)]
    ).to_csv(out_dir / "eigenvectors.csv")
    np.save(out_dir / "X_pca_full.npy", Z_full)

    # Step 2: Plot original dataset using top-3 features (PC1+PC2 energy for numeric; variance for OHE)
    if n_num >= 3:
        score = pca.eigenvectors_[:n_num, 0] ** 2 + pca.eigenvectors_[:n_num, 1] ** 2
        top3 = np.argsort(score)[::-1][:3]
        X_orig = X[:, top3]
        note = ""
    else:
        top3 = np.argsort(X.var(axis=0))[::-1][:3]
        rng = np.random.default_rng(0)
        X_orig = X[:, top3] + rng.uniform(-0.04, 0.04, size=(n_samples, 3))
        note = " (OHE + jitter)"
    f0, f1, f2 = [feat_names[i] for i in top3]
    _save_2d(X_orig[:, :2], y_true, f0, f1, f"Original {dataset} (2D){note}", plot_dir / "original_2d.png")
    _save_3d(X_orig, y_true, (f0, f1, f2), f"Original {dataset} (3D){note}", plot_dir / "original_3d.png")

    # Step 8: Plot PCA subspace (2D & 3D) + scree/cumulative variance + top loadings
    evr = pca.explained_variance_ratio_ * 100
    _save_2d(Z_full[:, :2], y_true, f"PC1 ({evr[0]:.1f}%)", f"PC2 ({evr[1]:.1f}%)",
             f"MyPCA 2D — {dataset} ({evr[:2].sum():.1f}% var)", plot_dir / "pca_2d.png")
    _save_3d(Z_full[:, :3], y_true,
             (f"PC1 ({evr[0]:.1f}%)", f"PC2 ({evr[1]:.1f}%)", f"PC3 ({evr[2]:.1f}%)"),
             f"MyPCA 3D — {dataset} ({evr[:3].sum():.1f}% var)", plot_dir / "pca_3d.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ks = np.arange(1, d + 1)
    ax1.plot(ks, pca.eigenvalues_, marker="o", markersize=3)
    ax1.set(xlabel="Component", ylabel="Eigenvalue", title=f"Scree Plot — {dataset}")
    ax2.plot(ks, pca.cumulative_variance_ratio_ * 100, marker="o", markersize=3)
    for thr, col in [(80, "orange"), (90, "red"), (95, "green")]:
        k_t = thresholds[f"k_{thr}"]
        ax2.axhline(thr, color=col, linestyle="--", alpha=0.6, label=f"{thr}% (k={k_t})")
    ax2.set(xlabel="Number of Components (k)", ylabel="Cumulative Variance (%)",
            title=f"Cumulative Explained Variance — {dataset}", ylim=(0, 103))
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(plot_dir / "scree_cumulative_variance.png", **SAVE_KWARGS)
    plt.close(fig)

    # Top feature loadings on PC1 & PC2
    top_n = min(10, d)
    loading_mag = np.linalg.norm(pca.eigenvectors_[:, :2], axis=1)
    idx = np.argsort(loading_mag)[::-1][:top_n][::-1]
    fig, ax = plt.subplots(figsize=(7.5, max(4, top_n * 0.4)))
    y_pos = np.arange(top_n)
    ax.barh(y_pos - 0.18, pca.eigenvectors_[idx, 0], height=0.35, label="PC1")
    ax.barh(y_pos + 0.18, pca.eigenvectors_[idx, 1], height=0.35, label="PC2")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([feat_names[i] for i in idx], fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(xlabel="Eigenvector Loading", title=f"Top {top_n} Feature Loadings — {dataset}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "pca_loadings.png", **SAVE_KWARGS)
    plt.close(fig)

    # Step 9: Reconstruction error across all k (reusing Z_full and X_hat)
    total_ss = float(np.sum((X - pca.mean_) ** 2))
    rec_rows = []
    for k in range(1, d + 1):
        X_hat = pca.inverse_transform(Z_full[:, :k])
        diff = X - X_hat
        mse = float(np.mean(diff ** 2))
        row = {
            "k": k,
            "cum_var_ratio": round(float(pca.cumulative_variance_ratio_[k - 1]), 5),
            "mse_all": round(mse, 6),
            "rmse_all": round(float(np.sqrt(mse)), 6),
            "relative_error": round(float(np.sum(diff ** 2) / total_ss) if total_ss > 0 else 0.0, 6),
        }
        if n_num > 0:
            row["mse_numeric"] = round(float(np.mean(diff[:, :n_num] ** 2)), 6)
        if n_num < d:
            ohe_hat = X_hat[:, n_num:]
            row["mse_ohe"] = round(float(np.mean(diff[:, n_num:] ** 2)), 6)
            out_of_01 = (ohe_hat < -OHE_BOUNDS_TOL) | (ohe_hat > 1.0 + OHE_BOUNDS_TOL)
            row["ohe_out_of_01_pct"] = round(float(np.mean(out_of_01) * 100), 2)
        rec_rows.append(row)

    rec_df = pd.DataFrame(rec_rows)
    rec_df.to_csv(out_dir / "reconstruction_error.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rec_df["k"], rec_df["mse_all"], marker="o", markersize=3, label="Overall MSE")
    if "mse_numeric" in rec_df and "mse_ohe" in rec_df:
        ax.plot(rec_df["k"], rec_df["mse_numeric"], linestyle="--", label="Numeric cols MSE")
        ax.plot(rec_df["k"], rec_df["mse_ohe"], linestyle=":", label="OHE cols MSE")
    ax.set(xlabel="Number of Components (k)", ylabel="Reconstruction MSE",
           title=f"PCA Reconstruction Error — {dataset}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "reconstruction_error.png", **SAVE_KWARGS)
    plt.close(fig)

    return pca


# ---------------------------------------------------------------------------
# 2. Slide 12: MyPCA vs sklearn PCA / IncrementalPCA / KernelPCA
# ---------------------------------------------------------------------------

def run_sklearn_pca_comparison(dataset: str, X: np.ndarray, y_true: np.ndarray,
                               my_pca: MyPCA) -> None:
    out_dir = RESULTS_DIR / "pca" / dataset
    plot_dir = out_dir / "plots"
    Z_ref = my_pca.transform(X, n_components=2)
    batch_size = min(max(2 * X.shape[1], 64), len(X))

    # All KernelPCA variants use fit_inverse_transform=False so fit timing/memory are comparable
    models = [
        ("MyPCA (NumPy)", True, lambda: MyPCA(n_components=2).fit(X)),
        ("sklearn PCA (full)", True, lambda: SklearnPCA(n_components=2, svd_solver="full").fit(X)),
        ("IncrementalPCA", True, lambda: IncrementalPCA(n_components=2, batch_size=batch_size).fit(X)),
        ("KernelPCA (rbf)", False, lambda: KernelPCA(n_components=2, kernel="rbf", random_state=0).fit(X)),
        ("KernelPCA (poly)", False, lambda: KernelPCA(n_components=2, kernel="poly", random_state=0).fit(X)),
        ("KernelPCA (cosine)", False, lambda: KernelPCA(n_components=2, kernel="cosine", random_state=0).fit(X)),
    ]

    rows, projections = [], {}
    for name, is_linear, fit_fn in models:
        model, dt, mem = _time_and_mem(fit_fn)
        Z = model.transform(X)
        Z_plot = _align_signs(Z_ref, Z) if is_linear else Z
        projections[name] = Z_plot

        val_diff, proj_diff, mse_2d = np.nan, np.nan, np.nan
        if is_linear:
            vals = model.eigenvalues_[:2] if hasattr(model, "eigenvalues_") else model.explained_variance_
            val_diff = float(np.max(np.abs(my_pca.eigenvalues_[:2] - vals)))
            proj_diff = round(float(np.max(np.abs(Z_ref - Z_plot))), 6)
            mse_2d = round(float(np.mean((X - model.inverse_transform(Z)) ** 2)), 6)

        tw = round(float(trustworthiness(X, Z_plot, n_neighbors=15)), 4)
        rows.append({
            "dataset": dataset,
            "method": name,
            "fit_time_sec": dt,
            "peak_traced_mib": mem,
            "trustworthiness_2d": tw,
            "max_eigenval_diff": val_diff,
            "max_proj_diff_vs_mypca": proj_diff,
            "mse_2d": mse_2d,
        })

    pd.DataFrame(rows).to_csv(out_dir / "sklearn_comparison.csv", index=False)

    # 2x2 visual comparison: MyPCA, sklearn PCA, IncrementalPCA, KernelPCA (rbf)
    panel_names = ["MyPCA (NumPy)", "sklearn PCA (full)", "IncrementalPCA", "KernelPCA (rbf)"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for ax, name in zip(axes.flat, panel_names):
        _scatter_2d(ax, projections[name], y_true, "Dim 1", "Dim 2", name, show_legend=False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    ncol = 1 if len(labels) <= 10 else 2
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(0.99, 0.5), fontsize=8, ncol=ncol)
    fig.suptitle(f"PCA Variants Comparison — {dataset}", fontsize=13)
    plt.tight_layout(rect=[0, 0, 0.98, 0.96])
    plt.savefig(plot_dir / "pca_variants_2d.png", **SAVE_KWARGS)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Isomap analysis + PCA vs Isomap comparison
# ---------------------------------------------------------------------------

def run_isomap_analysis(dataset: str, X: np.ndarray, y_true: np.ndarray,
                        my_pca: MyPCA) -> None:
    out_dir = RESULTS_DIR / "isomap" / dataset
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Sweep n_neighbors on 2D Isomap and inspect exact graph connectivity + geodesic error
    sweep_rows = []
    for nn in ISOMAP_NEIGHBORS:
        if nn >= len(X):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            iso, dt, mem = _time_and_mem(
                lambda n=nn: Isomap(n_neighbors=n, n_components=2, n_jobs=-1).fit(X)
            )
        n_comp, _ = connected_components(iso.nbrs_.kneighbors_graph(X), directed=False)
        tw = round(float(trustworthiness(X, iso.embedding_, n_neighbors=15)), 4)
        sweep_rows.append({
            "dataset": dataset,
            "n_neighbors": nn,
            "n_connected_components": int(n_comp),
            "reconstruction_error": round(float(iso.reconstruction_error()), 6),
            "trustworthiness_2d": tw,
            "fit_time_sec": dt,
            "peak_traced_mib": mem,
        })

    sweep_df = pd.DataFrame(sweep_rows)
    # Select smallest connected n_neighbors >= 15: avoids disconnected graphs at small k
    # and manifold short-circuiting toward linear MDS at very large k
    connected = sweep_df[sweep_df["n_connected_components"] == 1]
    candidates = connected[connected["n_neighbors"] >= 15]
    if candidates.empty:
        candidates = connected
    if candidates.empty:
        best_row = sweep_df.sort_values(["n_connected_components", "reconstruction_error"]).iloc[0]
        print(f"[isomap/{dataset}] WARNING: no fully connected k found; using repaired graph at k={int(best_row['n_neighbors'])}")
    else:
        best_row = candidates.sort_values("n_neighbors").iloc[0]
    best_nn = int(best_row["n_neighbors"])
    sweep_df["is_selected"] = sweep_df["n_neighbors"] == best_nn
    sweep_df.to_csv(out_dir / "isomap_sweep.csv", index=False)

    # Sensitivity plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4))
    ax1.plot(sweep_df["n_neighbors"], sweep_df["reconstruction_error"], marker="o")
    ax1.axvline(best_nn, color="red", linestyle="--", alpha=0.6, label=f"Selected k={best_nn}")
    ax1.set(xlabel="n_neighbors", ylabel="Geodesic Reconstruction Error", title=f"Isomap Error — {dataset}")
    ax1.legend()
    ax2.plot(sweep_df["n_neighbors"], sweep_df["fit_time_sec"], marker="o", color="darkorange")
    ax2.set(xlabel="n_neighbors", ylabel="Fit Time (s)", title=f"Isomap Fit Time — {dataset}")
    plt.tight_layout()
    plt.savefig(plot_dir / "isomap_neighbors_sensitivity.png", **SAVE_KWARGS)
    plt.close(fig)

    # Final 2D and 3D Isomap embeddings at selected n_neighbors
    iso2 = Isomap(n_neighbors=best_nn, n_components=2, n_jobs=-1)
    Z_iso_2d = iso2.fit_transform(X)
    iso3 = Isomap(n_neighbors=best_nn, n_components=3, n_jobs=-1)
    Z_iso_3d = iso3.fit_transform(X)

    np.save(out_dir / "X_isomap_2d.npy", Z_iso_2d)
    np.save(out_dir / "X_isomap_3d.npy", Z_iso_3d)

    _save_2d(Z_iso_2d, y_true, "Isomap 1", "Isomap 2",
             f"Isomap 2D — {dataset} (n_neighbors={best_nn})", plot_dir / "isomap_2d.png")
    _save_3d(Z_iso_3d, y_true, ("Isomap 1", "Isomap 2", "Isomap 3"),
             f"Isomap 3D — {dataset} (n_neighbors={best_nn})", plot_dir / "isomap_3d.png")

    # Side-by-side PCA vs Isomap (2D)
    Z_pca_2d = my_pca.transform(X, n_components=2)
    evr = my_pca.explained_variance_ratio_ * 100
    tw_pca = trustworthiness(X, Z_pca_2d, n_neighbors=15)
    tw_iso = trustworthiness(X, Z_iso_2d, n_neighbors=15)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    _scatter_2d(ax1, Z_pca_2d, y_true, f"PC1 ({evr[0]:.1f}%)", f"PC2 ({evr[1]:.1f}%)",
                f"PCA 2D ({evr[:2].sum():.1f}% var, tw={tw_pca:.3f})", show_legend=False)
    _scatter_2d(ax2, Z_iso_2d, y_true, "Isomap 1", "Isomap 2",
                f"Isomap 2D (nn={best_nn}, tw={tw_iso:.3f})", show_legend=True)
    fig.suptitle(f"PCA vs Isomap — {dataset}", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(plot_dir / "pca_vs_isomap_2d.png", **SAVE_KWARGS)
    plt.close(fig)

    print(f"[isomap/{dataset}] Selected n_neighbors={best_nn} (components={int(best_row['n_connected_components'])}, "
          f"2D err={iso2.reconstruction_error():.4f}, 2D tw={tw_iso:.4f}, 3D err={iso3.reconstruction_error():.4f})")


def main():
    for ds in DATASETS:
        X, y_true, meta = load_preprocessed(ds)
        my_pca = run_pca_analysis(ds, X, y_true, meta)
        run_sklearn_pca_comparison(ds, X, y_true, my_pca)
        run_isomap_analysis(ds, X, y_true, my_pca)
    print("\nAll PCA & Isomap visualizations complete.")


if __name__ == "__main__":
    main()
