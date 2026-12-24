"""XGBoost classifier: boosted trees that follow the slope and the curvature of the loss."""

import numpy as np

from Core.model import Estimator, class_indices, one_hot
from Core.tensor import Tensor
from Tree.cart import TreeNode
from Tree.regression_tree import RegressionTreeRegressor


class _Bins:
    """The samples sorted once and for all between the thresholds, so that a node tries all its splits in one go.

    A cell is a value above the first threshold of its feature. The others are not kept: they go left of every
    threshold, and what is on the left is the total minus what is on the right. Data full of zeros is thus fast.
    """

    def __init__(self, x_data: np.ndarray, candidates: list[np.ndarray]):
        self.x_data = x_data
        sizes = np.array([len(thresholds) for thresholds in candidates], dtype=int)
        self.features = np.repeat(np.arange(len(candidates)), sizes)
        self.thresholds = np.concatenate(candidates) if candidates else np.empty(0)
        self.ends = np.cumsum(sizes)[sizes > 0] - 1  # last threshold of each feature

        rows, numbers = [], []
        for feature_index, (thresholds, start) in enumerate(zip(candidates, np.cumsum(sizes) - sizes)):
            passed = np.searchsorted(thresholds, x_data[:, feature_index])  # thresholds below the value, all for NaN
            above = np.flatnonzero(passed)
            rows.append(above)
            numbers.append(start + passed[above] - 1)  # the last threshold it is above
        self.rows = np.concatenate(rows)
        self.numbers = np.concatenate(numbers)

    def above(self, numbers: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
        """Sum of the weights of the cells above each threshold, or their count."""

        sums = np.bincount(numbers, weights, len(self.thresholds))
        backward = np.cumsum(sums[::-1])[::-1]
        after = np.append(backward, 0)[self.ends + 1]  # what belongs to the next features
        return backward - np.repeat(after, np.diff(self.ends, prepend=-1))


class XGBoostClassifier(Estimator):
    """Gradient boosting classifier with a softmax over the classes, as in XGBoost.

    Each round adds one tree per class. A tree looks at two numbers per sample: the gradient (how wrong the
    score is) and the hessian (how fast this error changes). They give the best value of a leaf,
    ``sum(gradients) / (sum(hessians) + l2_regularization)``, and the gain of a split.

    Parameters
    ----------
    n_rounds : int, default=50
        Number of boosting rounds. Each one adds a tree per class.
    learning_rate : float, default=0.1
        Share of each new tree added to the scores.
    max_depth : int, optional, default=3
        Maximum depth of each tree. None means unlimited.
    min_samples_split : int, default=2
        Minimum number of samples to split a node.
    min_samples_leaf : int, default=1
        Minimum number of samples in a leaf node.
    min_child_weight : float, default=1.0
        Minimum sum of hessians in a leaf node. Samples the model is already sure about weigh almost nothing.
    subsample : float, default=1.0
        Share of the samples drawn for each tree.
    split_strategy : str, default='quantile'
        Threshold candidate generation strategy: 'quantile' or 'unique'.
    max_split_candidates : int, default=128
        Maximum number of thresholds tested for each feature when using quantiles.
    l2_regularization : float, default=1.0
        Added to the sum of hessians: shrinks the leaf values, above all those of small leaves.
    random_state : int, optional
        Random seed for reproducibility. Without it, follows ``np.random.seed``.
    verbose : bool, default=False
        Whether to print the progress of the training.
    """

    def __init__(
        self,
        n_rounds: int = 50,
        learning_rate: float = 0.1,
        max_depth: int | None = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        split_strategy: str = "quantile",
        max_split_candidates: int = 128,
        l2_regularization: float = 1.0,
        random_state: int | None = None,
        verbose: bool = False,
        min_child_weight: float = 1.0,
    ):
        super().__init__()

        if n_rounds < 1:
            raise ValueError("n_rounds must be >= 1")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if not 0 < subsample <= 1.0:
            raise ValueError("subsample must be in the interval (0, 1]")
        if l2_regularization < 0:
            raise ValueError("l2_regularization must be >= 0")
        if min_child_weight < 0:
            raise ValueError("min_child_weight must be >= 0")

        self.n_rounds = n_rounds
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.split_strategy = split_strategy
        self.max_split_candidates = max_split_candidates
        self.l2_regularization = l2_regularization
        self.random_state = random_state
        self.verbose = verbose

        self.classes_: np.ndarray | None = None
        self.n_classes_ = 0
        self.base_scores_: np.ndarray | None = None
        self.boosters_: list[list[RegressionTreeRegressor]] = []

    def fit(self, x: Tensor, y: Tensor) -> "XGBoostClassifier":
        """Fit on features of shape (n_samples, n_features) and classes (one-hot or integers)."""

        x_data = x.numpy().astype(float)
        targets = self._prepare_targets(y.numpy())
        n_samples, _ = x_data.shape
        self.n_classes_ = targets.shape[1]
        self.classes_ = np.arange(self.n_classes_, dtype=int)

        target_priors = np.clip(np.mean(targets, axis=0), 1e-6, 1.0 - 1e-6)
        self.base_scores_ = np.log(target_priors).astype(np.float32)
        scores = np.tile(self.base_scores_.astype(float), (n_samples, 1))
        bins = _Bins(x_data, self._candidates(x_data))
        self.boosters_ = [[] for _ in range(self.n_classes_)]

        rng = np.random.default_rng(np.random.randint(2**31) if self.random_state is None else self.random_state)
        for round_idx in range(self.n_rounds):
            if self.verbose:
                print(f"Boosting round {round_idx + 1}/{self.n_rounds}...")

            probabilities = self._softmax(scores)
            gradients = targets - probabilities
            hessians = 2.0 * probabilities * (1.0 - probabilities)  # As in XGBoost 2
            for class_index in range(self.n_classes_):
                tree = RegressionTreeRegressor(
                    max_depth=self.max_depth,
                    min_samples_split=self.min_samples_split,
                    min_samples_leaf=self.min_samples_leaf,
                    split_strategy=self.split_strategy,
                    max_split_candidates=self.max_split_candidates,
                    l2_regularization=self.l2_regularization,
                    random_state=None if self.random_state is None else self.random_state + round_idx + class_index,
                )
                tree.root = self._grow(
                    bins, self._sample_indices(n_samples, rng), gradients[:, class_index], hessians[:, class_index]
                )
                tree._mark_fitted()

                for rows, value in tree._leaves(x_data):
                    scores[rows, class_index] += self.learning_rate * value
                self.boosters_[class_index].append(tree)

        self._mark_fitted()
        return self

    def predict_proba(self, x: Tensor) -> Tensor:
        """Class probabilities of shape (n_samples, n_classes)."""

        self._check_fitted()
        scores = self._compute_scores(x.numpy().astype(np.float32))
        return Tensor(self._softmax(scores).astype(np.float32))

    def predict(self, x: Tensor) -> Tensor:
        """Predicted classes, one-hot encoded."""

        return Tensor(one_hot(np.argmax(self.predict_proba(x).numpy(), axis=1), self.n_classes_))

    def _candidates(self, x_data: np.ndarray) -> list[np.ndarray]:
        """Thresholds to try for each feature, the same for all the trees."""

        chooser = RegressionTreeRegressor(
            split_strategy=self.split_strategy, max_split_candidates=self.max_split_candidates
        )
        return [chooser._split_candidates(column) for column in x_data.T]

    def _grow(
        self,
        bins: "_Bins",
        rows: np.ndarray,
        gradients: np.ndarray,
        hessians: np.ndarray,
        cells: np.ndarray | None = None,
        depth: int = 0,
    ) -> TreeNode:
        """Recursively build a tree. ``cells`` are the values of its samples, None meaning all of them."""

        total_gradient, total_hessian = gradients[rows].sum(), hessians[rows].sum()
        node = TreeNode(float(total_gradient / max(total_hessian + self.l2_regularization, 1e-16)))
        if len(rows) < self.min_samples_split or (self.max_depth is not None and depth >= self.max_depth):
            return node

        inside = np.zeros(len(gradients), dtype=bool)
        inside[rows] = True
        cells = np.flatnonzero(inside[bins.rows]) if cells is None else cells[inside[bins.rows[cells]]]

        cell_rows, cell_bins = bins.rows[cells], bins.numbers[cells]
        right_gradient = bins.above(cell_bins, gradients[cell_rows])
        right_hessian = bins.above(cell_bins, hessians[cell_rows])
        right_count = bins.above(cell_bins, None)
        left_gradient, left_hessian = total_gradient - right_gradient, total_hessian - right_hessian

        fewest = max(1, self.min_samples_leaf)
        allowed = (
            (right_count >= fewest)
            & (len(rows) - right_count >= fewest)
            & (np.minimum(left_hessian, right_hessian) >= self.min_child_weight)
        )
        gains = np.where(
            allowed,
            self._quality(left_gradient, left_hessian)
            + self._quality(right_gradient, right_hessian)
            - self._quality(total_gradient, total_hessian),
            0.0,
        )
        if not gains.size or gains.max() <= 1e-6:
            return node

        best = int(gains.argmax())
        node.is_leaf = False
        node.feature_index, node.threshold = int(bins.features[best]), float(bins.thresholds[best])
        left = bins.x_data[rows, node.feature_index] <= node.threshold
        node.left = self._grow(bins, rows[left], gradients, hessians, cells, depth + 1)
        node.right = self._grow(bins, rows[~left], gradients, hessians, cells, depth + 1)
        return node

    def _quality(self, gradient: np.ndarray, hessian: np.ndarray) -> np.ndarray:
        """How much the best value lowers the loss of a node."""

        return gradient**2 / np.maximum(hessian + self.l2_regularization, 1e-16)

    def _prepare_targets(self, y: np.ndarray) -> np.ndarray:
        """Convert labels to a dense one-hot matrix."""

        if y.ndim == 2 and y.shape[1] > 1:
            return y.astype(np.float32)

        return one_hot(*class_indices(y))

    def _compute_scores(self, x_data: np.ndarray) -> np.ndarray:
        """Aggregate base scores and boosting updates."""

        scores = np.tile(self.base_scores_, (len(x_data), 1)).astype(np.float32)
        for class_index, class_boosters in enumerate(self.boosters_):
            for tree in class_boosters:
                update = tree.predict(Tensor(x_data)).numpy()[:, 0]
                scores[:, class_index] += self.learning_rate * update
        return scores

    def _sample_indices(self, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        """Draw row-subsample indices for one boosting step."""

        if self.subsample >= 1.0:
            return np.arange(n_samples)

        sample_size = max(1, int(np.ceil(self.subsample * n_samples)))
        return rng.choice(n_samples, size=sample_size, replace=False)

    @staticmethod
    def _softmax(scores: np.ndarray) -> np.ndarray:
        """Stable softmax for class normalization."""

        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exponentiated = np.exp(shifted)
        return exponentiated / np.sum(exponentiated, axis=1, keepdims=True)
