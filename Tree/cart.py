"""CART (Classification and Regression Trees): how every tree grows and reads samples."""

from abc import abstractmethod
from typing import Iterator

import numpy as np

from Core.model import Estimator


class TreeNode:
    """Node of a tree. Samples with ``feature <= threshold`` go left, the others go right."""

    def __init__(self, value: np.ndarray | float | None = None):
        self.value = value  # Samples of each class (classification) or prediction (regression)
        self.feature_index: int | None = None
        self.threshold: float | None = None
        self.left: "TreeNode | None" = None
        self.right: "TreeNode | None" = None
        self.is_leaf = True


class CartTree(Estimator):
    """Base class of the trees. Subclasses say what a node predicts and how mixed its samples are."""

    def __init__(
        self,
        max_depth: int | None,
        min_samples_split: int,
        min_samples_leaf: int,
        split_strategy: str,
        max_split_candidates: int,
        random_state: int | None,
    ):
        super().__init__()
        if split_strategy not in ("quantile", "unique"):
            raise ValueError(f"split_strategy must be 'quantile' or 'unique', got {split_strategy}")
        if max_split_candidates < 2:
            raise ValueError("max_split_candidates must be >= 2")

        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.split_strategy = split_strategy
        self.max_split_candidates = max_split_candidates
        self.random_state = random_state
        self.root: TreeNode | None = None

    @abstractmethod
    def _node_value(self, y: np.ndarray) -> np.ndarray | float:
        """What a node keeps about its samples, to predict."""

    @abstractmethod
    def _is_pure(self, y: np.ndarray) -> bool:
        """Whether all the targets are the same, so that splitting is useless."""

    @abstractmethod
    def _impurity(self, y: np.ndarray) -> float:
        """How mixed the targets are."""

    def _build_tree(self, x: np.ndarray, y: np.ndarray, depth: int = 0) -> TreeNode:
        """Recursively build the tree."""

        node = TreeNode(self._node_value(y))
        if (
            len(y) < self.min_samples_split
            or self._is_pure(y)
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return node

        split = self._best_split(x, y)
        if split is None:
            return node

        node.is_leaf = False
        node.feature_index, node.threshold = split
        left = x[:, node.feature_index] <= node.threshold
        node.left = self._build_tree(x[left], y[left], depth + 1)
        node.right = self._build_tree(x[~left], y[~left], depth + 1)
        return node

    def _best_split(self, x: np.ndarray, y: np.ndarray) -> tuple[int, float] | None:
        """Feature and threshold that lower the impurity the most, or None if nothing does."""

        best_gain = 0.0
        best_split = None
        parent_impurity = self._impurity(y)

        for feature_index in range(x.shape[1]):
            feature_values = x[:, feature_index]
            for threshold in self._split_candidates(feature_values):
                left = feature_values <= threshold
                n_left = np.sum(left)
                n_right = len(y) - n_left
                if n_left < max(1, self.min_samples_leaf) or n_right < max(1, self.min_samples_leaf):
                    continue

                children_impurity = n_left * self._impurity(y[left]) + n_right * self._impurity(y[~left])
                gain = parent_impurity - children_impurity / len(y)
                if gain > best_gain:
                    best_gain = gain
                    best_split = feature_index, float(threshold)

        return best_split

    def _split_candidates(self, feature_values: np.ndarray) -> np.ndarray:
        """Thresholds to try for a feature. Missing values (NaN) give none: they always go right."""

        feature_values = feature_values[~np.isnan(feature_values)]
        unique_values = np.unique(feature_values)
        if self.split_strategy == "unique" or unique_values.size <= self.max_split_candidates:
            return unique_values
        return np.unique(np.quantile(feature_values, np.linspace(0.0, 1.0, self.max_split_candidates)))

    def _leaves(self, x: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray | float]]:
        """Send all the samples down the tree. Gives the rows that reach each leaf, and its value."""

        waiting = [(self.root, np.arange(len(x)))]
        while waiting:
            node, rows = waiting.pop()
            if node.is_leaf:
                yield rows, node.value
                continue
            left = x[rows, node.feature_index] <= node.threshold
            waiting += [(node.left, rows[left]), (node.right, rows[~left])]
