"""
Runs one configuration of one algorithm on one dataset and prints all metrics and the confusion matrix.
The full sweeps that produce results/ are in experiments/run_<algo>.py.

Examples:
    python main.py --algorithm dbscan  --dataset glass       --eps 0.9 --min-samples 5 --metric euclidean
    python main.py --algorithm birch   --dataset hypothyroid --threshold 0.5 --n-clusters 4
    python main.py --algorithm kmeans  --dataset soybean     --n-clusters 15 --metric manhattan --seed 0
    python main.py --algorithm ikmeans --dataset soybean     --k-init 2 --k-max 40
    python main.py --algorithm clarans --dataset glass       --n-clusters 2 --metric manhattan
    python main.py --algorithm fcm     --dataset glass       --n-clusters 3 --m 2.0
"""

import argparse

import numpy as np

from algorithms.birch_model import BIRCHModel
from algorithms.clarans import CLARANS
from algorithms.dbscan_model import DBSCANModel
from algorithms.fcm import FuzzyCMeans
from algorithms.ikmeans import GMeans
from algorithms.kmeans import KMeans
from core.metrics import build_confusion_matrix, evaluate_clustering
from core.preprocessing import load_preprocessed
from core.runner import DATASETS

#one function per algorithm: command-line arguments -> model
MODELS = {
    "dbscan": lambda a: DBSCANModel(eps=a.eps, min_samples=a.min_samples, metric=a.metric or "euclidean",
                                    algorithm=a.nn_algorithm),
    "birch": lambda a: BIRCHModel(threshold=a.threshold, branching_factor=a.branching_factor,
                                  n_clusters=a.n_clusters or None),
    "kmeans": lambda a: KMeans(n_clusters=a.n_clusters or 3, init=a.km_init, metric=a.metric or "sqeuclidean",
                               max_iter=a.max_iter, tol=a.tol, random_state=a.seed),
    "ikmeans": lambda a: GMeans(alpha=a.alpha, k_init=a.k_init, k_max=a.k_max, min_split_size=a.min_split_size,
                                random_state=a.seed),
    "clarans": lambda a: CLARANS(n_clusters=a.n_clusters or 3, num_local=a.num_local, max_neighbour=a.max_neighbour,
                                 metric=a.metric or "euclidean", random_state=a.seed),
    "fcm": lambda a: FuzzyCMeans(n_clusters=a.n_clusters or 3, m=a.m, init=a.fcm_init, stop_criterion=a.stop_criterion,
                                 max_iter=a.max_iter, tol=a.tol, random_state=a.seed),
}


def parse_args():
    p = argparse.ArgumentParser(description="Run a single clustering configuration.")
    p.add_argument("--algorithm", required=True, choices=list(MODELS))
    p.add_argument("--dataset", required=True, choices=DATASETS)

    common = p.add_argument_group("shared")
    common.add_argument("--n-clusters", type=int, help="K / C (default 3, BIRCH default: no global step)")
    common.add_argument("--metric", help="dbscan: euclidean/manhattan/cosine (default euclidean), "
                                         "kmeans: sqeuclidean/manhattan (default sqeuclidean), "
                                         "clarans: euclidean/manhattan/cosine (default euclidean)")
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--max-iter", type=int, default=300)
    common.add_argument("--tol", type=float, default=1e-4)

    dbscan = p.add_argument_group("dbscan")
    dbscan.add_argument("--eps", type=float, default=0.5)
    dbscan.add_argument("--min-samples", type=int, default=5)
    dbscan.add_argument("--nn-algorithm", "--algorithm-param", default="auto",
                        choices=["auto", "ball_tree", "kd_tree", "brute"],
                        help="DBSCAN nearest-neighbour backend")

    birch = p.add_argument_group("birch")
    birch.add_argument("--threshold", type=float, default=0.5)
    birch.add_argument("--branching-factor", type=int, default=50)

    kmeans = p.add_argument_group("kmeans / ikmeans (G-Means)")
    kmeans.add_argument("--km-init", default="kmeans++", choices=["random", "kmeans++"])
    kmeans.add_argument("--alpha", type=float, default=0.0001, help="Anderson-Darling significance level")
    kmeans.add_argument("--k-init", type=int, default=1)
    kmeans.add_argument("--k-max", type=int, default=30)
    kmeans.add_argument("--min-split-size", type=int, default=25)

    clarans = p.add_argument_group("clarans")
    clarans.add_argument("--num-local", type=int, default=2)
    clarans.add_argument("--max-neighbour", type=int, default=25)

    fcm = p.add_argument_group("fcm")
    fcm.add_argument("--m", type=float, default=2.0, help="fuzzifier, > 1")
    fcm.add_argument("--fcm-init", default="random_centers", choices=["random_centers", "random_u", "kmeans++"])
    fcm.add_argument("--stop-criterion", default="centers", choices=["centers", "membership", "objective"])
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    X, y_true, meta = load_preprocessed(args.dataset)
    print(f"{args.dataset}: {meta['n_samples']} samples x {meta['n_features']} features, {meta['n_classes']} classes")

    labels = np.asarray(MODELS[args.algorithm](args).fit_predict(X), dtype=int)
    print(f"\n{args.algorithm.upper()} results:")
    for name, value in evaluate_clustering(X, labels, y_true).items():
        print(f"  {name:<20}{value}")
    print(f"\nConfusion matrix (rows = true classes, columns = clusters):\n{build_confusion_matrix(y_true, labels)}")
