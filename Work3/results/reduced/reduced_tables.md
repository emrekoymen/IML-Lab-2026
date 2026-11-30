# Clustering on Dimensionality-Reduced Data (Section 1.2, Tasks 3–4)

**Selected algorithm:** `ikmeans`

**Criterion:** Clustering quality = mean ARI of each algorithm's best (internally selected) config, averaged over the three datasets. ARI is used only to compare already-tuned algorithms, never to tune hyperparameters. Ties (<0.01) are broken by stability (lower mean ARI std).

## Algorithm selection (best configs, averaged over datasets)

| Algorithm | Quality: ARI | NMI | Silhouette | Efficiency: time (s) | Stability: ARI std | Interpretability: mean abs(k − #classes) | Selected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `kmeans` | 0.191 | 0.333 | 0.313 | 0.0236 | 0.068 | 3.3 |  |
| `ikmeans` | 0.228 | 0.382 | 0.218 | 0.3008 | 0.010 | 6.4 | ✅ |
| `clarans` | 0.180 | 0.314 | 0.230 | 0.0438 | 0.018 | 3.3 |  |

> Internal metrics (Silhouette, DBI) are computed in the original feature space for every variant so they are comparable; `Sil (reduced)` is measured in the space the algorithm saw.

## glass

| Variant | Dims | k | Silhouette | Sil (reduced) | DBI | ARI | NMI | F1-macro | ARI vs original | Cluster time (s) | Reduction time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original | 9 | 5.0 | 0.302 | 0.302 | 1.169 | 0.152 | 0.282 | 0.327 | 1.000 | 0.0110 ± 0.0005 | 0.0000 |
| pca_90var | 6 | 6.0 | 0.326 | 0.352 | 1.079 | 0.164 | 0.330 | 0.377 | 0.878 | 0.0166 ± 0.0008 | 0.0001 |
| pca_2d | 2 | 6.0 | 0.340 | 0.595 | 1.530 | 0.277 | 0.424 | 0.423 | 0.522 | 0.0135 ± 0.0001 | 0.0001 |
| isomap_2d | 2 | 9.0 | 0.230 | 0.454 | 1.564 | 0.180 | 0.327 | 0.446 | 0.608 | 0.0237 ± 0.0001 | 0.0210 |

## hypothyroid

| Variant | Dims | k | Silhouette | Sil (reduced) | DBI | ARI | NMI | F1-macro | ARI vs original | Cluster time (s) | Reduction time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original | 51 | 15.0 | 0.133 | 0.133 | 1.647 | 0.006 | 0.058 | 0.262 | 1.000 | 0.2170 ± 0.0227 | 0.0000 |
| pca_90var | 11 | 20.0 | 0.127 | 0.157 | 1.660 | 0.004 | 0.058 | 0.265 | 0.621 | 0.1545 ± 0.0011 | 0.0036 |
| pca_2d | 2 | 20.0 | 0.032 | 0.307 | 2.827 | 0.010 | 0.070 | 0.265 | 0.150 | 0.1764 ± 0.0021 | 0.0036 |
| isomap_2d | 2 | 1.0 | — | — | — | 0.000 | 0.000 | 0.240 | 0.000 | 0.0029 ± 0.0001 | 1.8930 |

## soybean

| Variant | Dims | k | Silhouette | Sil (reduced) | DBI | ARI | NMI | F1-macro | ARI vs original | Cluster time (s) | Reduction time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original | 99 | 26.2 ± 3.6 | 0.218 ± 0.019 | 0.218 ± 0.019 | 1.671 ± 0.087 | 0.525 ± 0.030 | 0.805 ± 0.014 | 0.776 ± 0.039 | 1.000 | 0.1699 ± 0.0650 | 0.0000 |
| pca_90var | 29 | 27.6 ± 3.6 | 0.201 ± 0.013 | 0.209 ± 0.012 | 1.746 ± 0.058 | 0.503 ± 0.024 | 0.775 ± 0.026 | 0.729 ± 0.095 | 0.782 ± 0.156 | 0.0843 ± 0.0279 | 0.0037 |
| pca_2d | 2 | 17.0 | 0.126 | 0.519 | 2.581 | 0.396 | 0.662 | 0.501 | 0.469 ± 0.155 | 0.0459 ± 0.0004 | 0.0037 |
| isomap_2d | 2 | 13.0 | 0.135 | 0.572 | 2.350 | 0.290 | 0.650 | 0.386 | 0.395 ± 0.201 | 0.0537 ± 0.0007 | 0.0619 |
