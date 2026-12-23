"""K-nearest neighbors classifier."""

import numpy as np

from Core.model import Estimator, class_indices, one_hot
from Core.tensor import Tensor


def squared_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared distance between every row of ``a`` and every row of ``b``."""

    # From a nearby origin: far from zero, the squares would be too large to keep small differences.
    a, b = a - b[0], b - b[0]
    squared = (a * a).sum(axis=1)[:, None] + (b * b).sum(axis=1) - 2.0 * (a @ b.T)
    return np.maximum(squared, 0.0)


class KNeighborsClassifier(Estimator):
    """A sample takes the most common class among its ``k`` nearest known samples.

    Distances mix all features: put them on the same scale first.
    """

    def __init__(self, k: int = 5):
        super().__init__()
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self.n_classes_ = 0

    def fit(self, x: Tensor, y: Tensor) -> "KNeighborsClassifier":
        """Remember the samples and their classes (one-hot or integers)."""

        if len(x) != len(y):
            raise ValueError("x and y must have the same number of samples")
        if self.k > len(x):
            raise ValueError(f"k={self.k} is more than the {len(x)} samples")
        self.x_ = x.numpy().astype(float)
        self.labels_, self.n_classes_ = class_indices(y.numpy())
        self._mark_fitted()
        return self

    def neighbors(self, x: Tensor) -> np.ndarray:
        """Indices of the ``k`` nearest known samples, nearest first."""

        self._check_fitted()
        distances = squared_distances(x.numpy().astype(float), self.x_)
        return np.argsort(distances, axis=1, kind="stable")[:, : self.k]

    def predict_proba(self, x: Tensor) -> Tensor:
        """Share of the votes received by each class."""

        votes = self.labels_[self.neighbors(x)]
        return Tensor(one_hot(votes, self.n_classes_).mean(axis=1))

    def predict(self, x: Tensor) -> Tensor:
        """Predicted classes, one-hot encoded."""

        return Tensor(one_hot(np.argmax(self.predict_proba(x).numpy(), axis=1), self.n_classes_))
