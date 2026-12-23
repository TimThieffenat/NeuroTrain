"""K-means clustering."""

import numpy as np

from Core.model import Estimator
from Core.tensor import Tensor
from Neighbors.knn import squared_distances


class KMeans(Estimator):
    """Split samples into ``k`` groups, without any label.

    Each sample joins the nearest center, then each center moves to the middle
    of its group, until nothing moves. ``history_`` keeps the centers of every
    step, to show how they travel.
    """

    def __init__(self, k: int = 3, max_iter: int = 100, random_state: int | None = None):
        super().__init__()
        if k < 1:
            raise ValueError("k must be >= 1")
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        self.k = k
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, x: Tensor, y: Tensor | None = None) -> "KMeans":
        """Find the centers. ``y`` is ignored."""

        data = x.numpy().astype(float)
        if self.k > len(data):
            raise ValueError(f"k={self.k} is more than the {len(data)} samples")

        # shortcut: one start only, which can miss the best groups; try several seeds if they overlap.
        centers = self._first_centers(data)
        self.history_ = [centers]
        for _ in range(self.max_iter):
            labels = np.argmin(squared_distances(data, centers), axis=1)
            # A center without any sample stays where it is.
            moved = np.array([
                data[labels == group].mean(axis=0) if np.any(labels == group) else centers[group]
                for group in range(self.k)
            ])
            if np.allclose(moved, centers):
                break
            centers = moved
            self.history_.append(centers)

        self.centers_ = centers
        self.inertia_ = float(squared_distances(data, centers).min(axis=1).sum())
        self._mark_fitted()
        return self

    def _first_centers(self, data: np.ndarray) -> np.ndarray:
        """k-means++: samples far from the centers already chosen are more likely."""

        rng = np.random if self.random_state is None else np.random.RandomState(self.random_state)
        centers = [data[rng.choice(len(data))]]
        while len(centers) < self.k:
            distances = squared_distances(data, np.array(centers)).min(axis=1)
            total = distances.sum()
            centers.append(data[rng.choice(len(data), p=distances / total if total > 0 else None)])
        return np.array(centers)

    def predict(self, x: Tensor) -> Tensor:
        """Group number of each sample."""

        self._check_fitted()
        return Tensor(np.argmin(squared_distances(x.numpy().astype(float), self.centers_), axis=1))
