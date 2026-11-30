"""
Single-config CLI runner for verification and report reproduction.

For full parameter sweeps run experiments/run_<algo>.py directly.

Examples
--------
python main.py --algorithm dbscan --dataset glass --eps 0.5 --min-samples 5 --metric euclidean
python main.py --algorithm birch  --dataset hypothyroid --threshold 0.5 --n-clusters 4
python main.py --algorithm kmeans --dataset soybean --n-clusters 15 --metric manhattan --seed 0
python main.py --algorithm ikmeans --dataset soybean --k-init 2 --k-max 40
python main.py --algorithm clarans --dataset glass --n-clusters 2 --metric manhattan
python main.py --algorithm fcm --dataset glass --n-clusters 3 --m 2.0
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from core.preprocessing import load_preprocessed
from core.metrics import evaluate_clustering, build_confusion_matrix


# ---------------------------------------------------------------------------
# Model factories — one per algorithm
# ---------------------------------------------------------------------------

def _make_dbscan(args):
    from sklearn.cluster import DBSCAN
    return DBSCAN(eps=args.eps, min_samples=args.min_samples,
                  metric=args.metric, algorithm=args.nn_algorithm)


def _make_birch(args):
    from sklearn.cluster import Birch
    n = None if args.n_clusters == 0 else args.n_clusters
    return Birch(threshold=args.threshold, branching_factor=args.branching_factor,
                 n_clusters=n)


def _make_kmeans(args):
    from algorithms.kmeans import KMeans
    k = args.n_clusters if args.n_clusters > 0 else 3
    km_metric = args.metric if args.metric in ("sqeuclidean", "manhattan") else "sqeuclidean"
    return KMeans(n_clusters=k, init=args.km_init, metric=km_metric,
                  max_iter=args.max_iter, tol=args.tol, random_state=args.seed)


def _make_ikmeans(args):
    from algorithms.ikmeans import GMeans
    return GMeans(alpha=args.alpha, k_init=args.k_init, k_max=args.k_max,
                  min_split_size=args.min_split_size, random_state=args.seed)


def _make_clarans(args):
    from algorithms.clarans import CLARANS
    k = args.n_clusters if args.n_clusters > 0 else 3
    return CLARANS(
        n_clusters=k,
        num_local=args.num_local,
        max_neighbour=args.max_neighbour,
        metric=args.metric,
        random_state=args.seed,
    )


def _make_fcm(args):
    from algorithms.fcm import FuzzyCMeans
    c = args.n_clusters if args.n_clusters > 0 else 3
    return FuzzyCMeans(
        n_clusters=c,
        m=args.m,
        init=args.init,
        stop_criterion=args.stop_criterion,
        max_iter=args.max_iter,
        tol=args.tol,
        random_state=args.seed,
    )


FACTORIES = {
    "dbscan": _make_dbscan,
    "birch": _make_birch,
    "kmeans": _make_kmeans,
    "ikmeans": _make_ikmeans,
    "clarans": _make_clarans,
    "fcm": _make_fcm,
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run a single clustering configuration.")
    p.add_argument("--algorithm", required=True, choices=list(FACTORIES),
                   help="Algorithm to run")
    p.add_argument("--dataset", required=True, choices=["glass", "hypothyroid", "soybean"],
                   help="Dataset name")

    # DBSCAN
    p.add_argument("--eps", type=float, default=0.5)
    p.add_argument("--min-samples", type=int, default=5)
    p.add_argument("--metric", type=str, default="euclidean",
                   help="Distance metric (dbscan: euclidean/cosine/manhattan; kmeans: sqeuclidean/manhattan; clarans: euclidean/manhattan/cosine)")
    p.add_argument("--nn-algorithm", dest="nn_algorithm", default="auto",
                   help="DBSCAN internal algorithm (auto/ball_tree/kd_tree/brute)")

    # BIRCH
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--branching-factor", type=int, default=50)
    p.add_argument("--n-clusters", type=int, default=0,
                   help="Number of clusters (0 = None for BIRCH)")

    # K-Means / G-Means (IKM)
    p.add_argument("--km-init", type=str, default="kmeans++", choices=["random", "kmeans++"],
                   help="K-Means initialization")
    p.add_argument("--alpha", type=float, default=0.0001, help="G-Means Anderson-Darling significance")
    p.add_argument("--k-init", type=int, default=1, help="G-Means initial number of centres")
    p.add_argument("--k-max", type=int, default=30, help="G-Means maximum k")
    p.add_argument("--min-split-size", type=int, default=25, help="G-Means minimum cluster size to test")

    # Stochastic / CLARANS / FCM
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-local", type=int, default=2, help="CLARANS num_local restarts")
    p.add_argument("--max-neighbour", type=int, default=25, help="CLARANS max_neighbour")
    p.add_argument("--m", type=float, default=2.0, help="FCM fuzzifier")
    p.add_argument("--init", type=str, default="random_centers",
                   choices=["random_centers", "random_u", "kmeans++"],
                   help="FCM initialization strategy")
    p.add_argument("--stop-criterion", type=str, default="centers",
                   choices=["centers", "membership", "objective"],
                   help="FCM stopping criterion")
    p.add_argument("--max-iter", type=int, default=300, help="Max iterations (FCM)")
    p.add_argument("--tol", type=float, default=1e-4, help="Convergence tolerance (FCM)")
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    print(f"\nLoading {args.dataset}...")
    X, y_true, meta = load_preprocessed(args.dataset)
    print(f"  {meta['n_samples']} samples × {meta['n_features']} features  "
          f"({meta['n_classes']} classes)")

    model = FACTORIES[args.algorithm](args)
    print(f"\nRunning {args.algorithm.upper()}...")
    labels = np.asarray(model.fit_predict(X), dtype=int)

    results = evaluate_clustering(X, labels, y_true)
    cm = build_confusion_matrix(y_true, labels)

    print("\n--- Results ---")
    for k, v in results.items():
        print(f"  {k:<22}: {v}")

    print("\n--- Confusion matrix (true rows × cluster cols) ---")
    print(cm.to_string())


if __name__ == "__main__":
    main()
