"""Decision tree classifier."""

import numpy as np

from Core.model import class_indices, one_hot
from Core.tensor import Tensor
from Tree.cart import CartTree


class DecisionTreeClassifier(CartTree):
    """Decision tree classifier using the CART algorithm.

    Parameters
    ----------
    max_depth : int, optional
        Maximum depth of the tree. None means unlimited.
    min_samples_split : int, default=2
        Minimum number of samples to split a node.
    min_samples_leaf : int, default=1
        Minimum number of samples in a leaf node.
    criterion : str, default='gini'
        Splitting criterion: 'gini' or 'entropy'.
    split_strategy : str, default='quantile'
        Threshold candidate generation strategy: 'quantile' or 'unique'.
    max_split_candidates : int, default=128
        Maximum number of thresholds tested for each feature when using quantiles.
    random_state : int, optional
        Kept for compatibility: building a tree uses no randomness.
    """

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        criterion: str = "gini",
        split_strategy: str = "quantile",
        max_split_candidates: int = 128,
        random_state: int | None = None,
    ):
        super().__init__(
            max_depth, min_samples_split, min_samples_leaf, split_strategy, max_split_candidates, random_state
        )
        if criterion not in ("gini", "entropy"):
            raise ValueError(f"criterion must be 'gini' or 'entropy', got {criterion}")
        self.criterion = criterion
        self.classes_: np.ndarray | None = None
        self.n_classes_ = 0

    def fit(self, x: Tensor, y: Tensor, n_classes: int | None = None) -> "DecisionTreeClassifier":
        """Fit the tree on features of shape (n_samples, n_features) and classes (one-hot or integers).

        ``n_classes`` is the number of classes, when some may be missing from ``y``.
        """

        labels, found = class_indices(y.numpy())
        self.n_classes_ = n_classes or found
        self.classes_ = np.arange(self.n_classes_)
        self.root = self._build_tree(x.numpy().astype(float), labels)
        self._mark_fitted()
        return self

    def _node_value(self, y: np.ndarray) -> np.ndarray:
        return np.bincount(y, minlength=self.n_classes_)

    def _is_pure(self, y: np.ndarray) -> bool:
        return bool(np.all(y == y[0]))

    def _impurity(self, y: np.ndarray) -> float:
        """Gini impurity or entropy."""

        probabilities = np.bincount(y, minlength=self.n_classes_) / len(y)
        if self.criterion == "gini":
            return 1.0 - np.sum(probabilities ** 2)
        probabilities = probabilities[probabilities > 0]  # log(0) does not exist
        return -np.sum(probabilities * np.log2(probabilities))

    def predict_proba(self, x: Tensor) -> Tensor:
        """Class probabilities of shape (n_samples, n_classes)."""

        self._check_fitted()
        probabilities = np.zeros((len(x), self.n_classes_), dtype=np.float32)
        for rows, class_counts in self._leaves(x.numpy().astype(float)):
            probabilities[rows] = class_counts / np.sum(class_counts)
        return Tensor(probabilities)

    def predict(self, x: Tensor) -> Tensor:
        """Predicted classes, one-hot encoded."""

        return Tensor(one_hot(np.argmax(self.predict_proba(x).numpy(), axis=1), self.n_classes_))
