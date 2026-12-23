"""DBSCAN clustering."""

from collections import deque

import numpy as np

from Core.model import Estimator
from Core.tensor import Tensor
from Neighbors.knn import squared_distances


class DBSCAN(Estimator):
    """Groups spread from neighbor to neighbor, whatever their shape.

    A sample with at least ``min_samples`` samples within ``eps`` (itself
    included) is a core sample: everything around it joins its group. Samples
    that no group reaches are outliers, with the label -1.

    ``order_`` keeps the order in which samples joined, to show the groups grow.
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 5):
        super().__init__()
        if eps <= 0:
            raise ValueError("eps must be > 0")
        if min_samples < 1:
            raise ValueError("min_samples must be >= 1")
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, x: Tensor, y: Tensor | None = None) -> "DBSCAN":
        """Find the groups. ``y`` is ignored."""

        self.x_ = x.numpy().astype(float)
        # shortcut: every pair is compared at once, fine up to about 10,000 samples; use a grid beyond.
        near = squared_distances(self.x_, self.x_) <= self.eps ** 2
        self.core_ = near.sum(axis=1) >= self.min_samples
        self.labels_ = np.full(len(self.x_), -1)
        self.n_clusters_ = 0
        order: list[int] = []

        for start in np.flatnonzero(self.core_):
            if self.labels_[start] != -1:
                continue
            self.labels_[start] = self.n_clusters_
            queue = deque([start])
            while queue:
                sample = queue.popleft()
                order.append(int(sample))
                if self.core_[sample]:
                    joining = np.flatnonzero(near[sample] & (self.labels_ == -1))
                    self.labels_[joining] = self.n_clusters_
                    queue.extend(joining)
            self.n_clusters_ += 1

        self.order_ = np.array(order, dtype=int)
        self._mark_fitted()
        return self

    def predict(self, x: Tensor) -> Tensor:
        """Group of the nearest core sample, or -1 when none is within ``eps``."""

        self._check_fitted()
        if self.n_clusters_ == 0:
            return Tensor(np.full(len(x), -1))
        distances = squared_distances(x.numpy().astype(float), self.x_[self.core_])
        labels = self.labels_[self.core_][np.argmin(distances, axis=1)]
        return Tensor(np.where(distances.min(axis=1) <= self.eps ** 2, labels, -1))
