"""
BIRCH through sklearn. n_clusters=None keeps the CF-tree leaf subclusters as the final clusters.
If the threshold is so large that the tree has fewer subclusters than n_clusters, sklearn warns.
We record that in extra_info_ instead of printing it.
"""

import warnings

from sklearn.cluster import Birch
from sklearn.exceptions import ConvergenceWarning


class BIRCHModel:
    def __init__(self, threshold=0.5, branching_factor=50, n_clusters=3):
        self.threshold = threshold
        self.branching_factor = branching_factor
        self.n_clusters = n_clusters

    def fit_predict(self, X):
        model = Birch(threshold=self.threshold, branching_factor=self.branching_factor,
                      n_clusters=self.n_clusters)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            labels = model.fit_predict(X)
        self.extra_info_ = {
            "n_subclusters": len(model.subcluster_centers_),
            "subcluster_warning": len(caught) > 0,
        }
        return labels.astype(int)
