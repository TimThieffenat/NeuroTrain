"""Regression tree implementation for boosting-style models."""

import numpy as np

from Core.tensor import Tensor
from Tree.cart import CartTree


class RegressionTreeRegressor(CartTree):
    """Regression tree using variance reduction splits.

    Parameters
    ----------
    max_depth : int, optional
        Maximum depth of the tree. None means unlimited.
    min_samples_split : int, default=2
        Minimum number of samples to split a node.
    min_samples_leaf : int, default=1
        Minimum number of samples in a leaf node.
    split_strategy : str, default='quantile'
        Threshold candidate generation strategy: 'quantile' or 'unique'.
    max_split_candidates : int, default=128
        Maximum number of thresholds tested for each feature when using quantiles.
    l2_regularization : float, default=0.0
        Shrinks leaf values toward zero by dividing the target mean by 1 + lambda.
    random_state : int, optional
        Kept for compatibility: building a tree uses no randomness.
    """

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        split_strategy: str = "quantile",
        max_split_candidates: int = 128,
        l2_regularization: float = 0.0,
        random_state: int | None = None,
    ):
        super().__init__(
            max_depth, min_samples_split, min_samples_leaf, split_strategy, max_split_candidates, random_state
        )
        if l2_regularization < 0:
            raise ValueError("l2_regularization must be >= 0")
        self.l2_regularization = l2_regularization

    def fit(self, x: Tensor, y: Tensor) -> "RegressionTreeRegressor":
        """Fit the tree on features of shape (n_samples, n_features) and one number per sample."""

        targets = y.numpy()
        if targets.ndim == 2 and targets.shape[1] != 1:
            raise ValueError("RegressionTreeRegressor expects scalar targets")
        self.root = self._build_tree(x.numpy().astype(float), targets.reshape(-1).astype(np.float32))
        self._mark_fitted()
        return self

    def _node_value(self, y: np.ndarray) -> float:
        return float(np.mean(y) / (1.0 + self.l2_regularization))

    def _is_pure(self, y: np.ndarray) -> bool:
        return np.allclose(y, y[0])

    def _impurity(self, y: np.ndarray) -> float:
        """Mean squared error around the leaf value."""

        return float(np.mean((y - self._node_value(y)) ** 2))

    def predict(self, x: Tensor) -> Tensor:
        """Predicted numbers, of shape (n_samples, 1)."""

        self._check_fitted()
        predictions = np.zeros((len(x), 1), dtype=np.float32)
        for rows, value in self._leaves(x.numpy().astype(float)):
            predictions[rows] = value
        return Tensor(predictions)
