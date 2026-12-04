"""DBSCAN through sklearn. Label -1 is noise. Note: ball_tree and kd_tree do not support cosine."""

from sklearn.cluster import DBSCAN


class DBSCANModel:
    def __init__(self, eps=0.5, min_samples=5, metric="euclidean", algorithm="auto"):
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.algorithm = algorithm  # nearest-neighbour search: auto, ball_tree, kd_tree or brute

    def fit_predict(self, X):
        model = DBSCAN(eps=self.eps, min_samples=self.min_samples, metric=self.metric,
                       algorithm=self.algorithm, n_jobs=-1)
        labels = model.fit_predict(X)
        self.extra_info_ = {"n_core_samples": len(model.core_sample_indices_)}
        return labels.astype(int)
