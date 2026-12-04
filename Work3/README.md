# IML Work 3: Clustering & Visualization

> **Datasets:** Glass (214 × 9, numeric) · Soybean (683 × 35, nominal) · Hypothyroid (3,772 × 29, mixed)

## Team

- **Hasti Sadat Mousavinia**
- **Michelle Miranda**
- **Emre Köymen**
- **Fatima Zahra Moudakir**

## Setup (Python 3.11)

```bash
cd Work3
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

In PyCharm: open `Work3/` as the project, set the interpreter to the venv above, and mark `Work3/` as Sources Root. All paths are relative to the project (`Path(__file__).resolve().parent`), so scripts work from any working directory.

## Project structure

```text
Work3/
├── data/                  glass.arff, hypothyroid.arff, soybean.arff
├── core/                  preprocessing, metrics, experiment runner, plotting (shared)
├── algorithms/
│   ├── dbscan_model.py    DBSCAN wrapper (sklearn)                Task 2
│   ├── birch_model.py     BIRCH wrapper (sklearn)                 Task 3
│   ├── kmeans.py          K-Means from scratch                    Task 4
│   ├── ikmeans.py         G-Means (improved K-Means) from scratch Task 5
│   ├── clarans.py         CLARANS from scratch                    Task 6
│   ├── fcm.py             Fuzzy C-Means from scratch              Task 7
│   └── pca.py             PCA from scratch (NumPy eigh)           §1.2
├── experiments/           one sweep script per algorithm + analysis scripts
├── results/               all CSVs, labels and plots (see below)
└── main.py                single-configuration CLI
```

Preprocessing (identical for every algorithm): numeric → median imputation + `StandardScaler`, nominal → mode imputation + one-hot encoding. Class labels are never used for clustering or hyperparameter selection, only for post-hoc external metrics.

## Reproducing all results

Run from `Work3/`, in this order (the last three depend on the earlier outputs). The whole pipeline takes about 6 minutes on a laptop.

```bash
python experiments/run_dbscan.py
python experiments/run_birch.py
python experiments/run_kmeans.py
python experiments/run_ikmeans.py
python experiments/run_clarans.py
python experiments/run_fcm.py
python experiments/run_visualization.py        # PCA (9 steps, console output) + sklearn PCA variants + Isomap
python experiments/run_reduced_clustering.py   # best algorithm on PCA/Isomap-reduced data + cluster plots
python experiments/compare_all.py              # cross-algorithm tables and plots
```

Every `run_<algo>.py` and `run_visualization.py` also accepts dataset names to rerun only part of it, e.g. `python experiments/run_kmeans.py glass soybean`.

| Script | Output folder | Content |
|---|---|---|
| `run_<algo>.py` | `results/<algo>/<dataset>/` | `runs.csv` (config × seed), `summary.csv` (mean ± std, `is_best`), `best_labels.npy`, `plots/` |
| `run_visualization.py` | `results/pca/<dataset>/`, `results/isomap/<dataset>/` | covariance matrix, eigenvalues/vectors, PCA console log, reconstruction error, 2D/3D plots, Isomap `n_neighbors` sweep |
| `run_reduced_clustering.py` | `results/reduced/` | algorithm selection table, metrics on original vs PCA(90%) / PCA-2D / Isomap-2D, cluster plots in PCA & Isomap space |
| `compare_all.py` | `results/comparison/` | best config per algorithm & dataset, metric agreement, bar charts, runtime/memory scaling |

## Changing hyperparameters

- **Sweeps:** edit the constants at the top of each `experiments/run_<algo>.py` (grids, `SEEDS`), and `build_grid()` combines them. Stochastic algorithms run with seeds `[0, 1, 2, 3, 4]`, DBSCAN and BIRCH are deterministic and run once.
- **Best config:** chosen in `core/runner.py` by the highest silhouette among configs with at least 2 clusters and at most 30% noise. Class labels are only used for the external metrics.
- **Reduced clustering:** `PCA_VARIANCE`, `CANDIDATES` and `SEEDS` at the top of `run_reduced_clustering.py`.
- **Isomap:** `ISOMAP_NEIGHBORS` in `run_visualization.py`.
- **Single configuration:** use `main.py`:

```bash
python main.py --algorithm dbscan  --dataset glass       --eps 0.9 --min-samples 5 --metric euclidean --nn-algorithm auto
python main.py --algorithm birch   --dataset hypothyroid --threshold 0.5 --branching-factor 50 --n-clusters 4
python main.py --algorithm kmeans  --dataset soybean     --n-clusters 15 --metric manhattan --km-init kmeans++ --seed 0
python main.py --algorithm ikmeans --dataset soybean     --alpha 0.0001 --k-init 2 --k-max 40 --min-split-size 25
python main.py --algorithm clarans --dataset glass       --n-clusters 2 --metric manhattan --num-local 2 --max-neighbour 25
python main.py --algorithm fcm     --dataset glass       --n-clusters 3 --m 2.0 --fcm-init kmeans++ --stop-criterion centers
```

`python main.py --help` lists every option. It prints all internal/external metrics and the confusion matrix.
