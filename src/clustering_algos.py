"""Lab-style clustering algorithms re-implemented with a scikit-learn-like API (fit / predict)."""
import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics import pairwise_distances


class MaximinClustering(BaseEstimator, ClusterMixin):
    """Maximin (farthest-first) distance algorithm: pick k centres, each new centre is the point
    whose distance to its nearest existing centre is maximal; assign points to the nearest centre."""

    def __init__(self, n_clusters=4, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        rng = np.random.RandomState(self.random_state)
        idx = [rng.randint(len(X))]
        d = pairwise_distances(X, X[idx]).min(axis=1)
        for _ in range(self.n_clusters - 1):
            nxt = int(d.argmax()); idx.append(nxt)
            d = np.minimum(d, pairwise_distances(X, X[[nxt]]).ravel())
        self.cluster_centers_ = X[idx]
        self.labels_ = self.predict(X)
        return self

    def predict(self, X):
        return pairwise_distances(np.asarray(X, float), self.cluster_centers_).argmin(axis=1)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_


class SimpleClusterSeeking(BaseEstimator, ClusterMixin):
    """Simple cluster-seeking algorithm: scan the data once; a point joins the nearest existing
    cluster if it lies within threshold T of that centre, otherwise it seeds a new cluster.
    Centres are then refined to the cluster means (one pass) and points re-assigned."""

    def __init__(self, threshold=3.0):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        centres = [X[0]]
        for x in X[1:]:
            d = np.linalg.norm(np.array(centres) - x, axis=1)
            if d.min() > self.threshold:
                centres.append(x)
        centres = np.array(centres)
        lab = pairwise_distances(X, centres).argmin(axis=1)
        self.cluster_centers_ = np.array([X[lab == k].mean(axis=0) if (lab == k).any() else centres[k]
                                          for k in range(len(centres))])
        self.labels_ = self.predict(X)
        return self

    def predict(self, X):
        return pairwise_distances(np.asarray(X, float), self.cluster_centers_).argmin(axis=1)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_
