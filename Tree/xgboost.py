"""Simplified XGBoost-style classifier built on regression trees."""

import numpy as np

from Core.model import Estimator, class_indices, one_hot
from Core.tensor import Tensor
from Tree.regression_tree import RegressionTreeRegressor


class XGBoostClassifier(Estimator):
    """Gradient boosting classifier with One-vs-Rest regression trees.

    This implementation intentionally focuses on the repo's current needs:
    classification with sequential residual fitting, row subsampling, learning-rate
    shrinkage, and leaf-value L2 regularization.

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
    subsample : float, default=1.0
        Share of the samples drawn for each tree.
    split_strategy : str, default='quantile'
        Threshold candidate generation strategy: 'quantile' or 'unique'.
    max_split_candidates : int, default=128
        Maximum number of thresholds tested for each feature when using quantiles.
    l2_regularization : float, default=1.0
        Shrinks leaf values toward zero by dividing the target mean by 1 + lambda.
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

        self.n_rounds = n_rounds
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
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

        x_data = x.numpy().astype(np.float32)
        targets = self._prepare_targets(y.numpy())
        n_samples, _ = x_data.shape
        self.n_classes_ = targets.shape[1]
        self.classes_ = np.arange(self.n_classes_, dtype=int)

        target_priors = np.clip(np.mean(targets, axis=0), 1e-6, 1.0 - 1e-6)
        self.base_scores_ = self._logit(target_priors).astype(np.float32)
        scores = np.tile(self.base_scores_, (n_samples, 1))
        self.boosters_ = [[] for _ in range(self.n_classes_)]

        rng = np.random.default_rng(np.random.randint(2**31) if self.random_state is None else self.random_state)
        for round_idx in range(self.n_rounds):
            if self.verbose:
                print(f"Boosting round {round_idx + 1}/{self.n_rounds}...")

            for class_index in range(self.n_classes_):
                class_scores = scores[:, class_index]
                class_probs = self._sigmoid(class_scores)
                residuals = targets[:, class_index] - class_probs

                sample_indices = self._sample_indices(n_samples, rng)
                tree = RegressionTreeRegressor(
                    max_depth=self.max_depth,
                    min_samples_split=self.min_samples_split,
                    min_samples_leaf=self.min_samples_leaf,
                    split_strategy=self.split_strategy,
                    max_split_candidates=self.max_split_candidates,
                    l2_regularization=self.l2_regularization,
                    random_state=None if self.random_state is None else self.random_state + round_idx + class_index,
                )
                tree.fit(
                    Tensor(x_data[sample_indices]),
                    Tensor(residuals[sample_indices].reshape(-1, 1).astype(np.float32)),
                )

                update = tree.predict(Tensor(x_data)).numpy()[:, 0]
                scores[:, class_index] += self.learning_rate * update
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
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        """Stable sigmoid."""

        return 1.0 / (1.0 + np.exp(-np.clip(values, -50.0, 50.0)))

    @staticmethod
    def _logit(values: np.ndarray) -> np.ndarray:
        """Stable logit transform."""

        clipped = np.clip(values, 1e-6, 1.0 - 1e-6)
        return np.log(clipped / (1.0 - clipped))

    @staticmethod
    def _softmax(scores: np.ndarray) -> np.ndarray:
        """Stable softmax for class normalization."""

        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exponentiated = np.exp(shifted)
        return exponentiated / np.sum(exponentiated, axis=1, keepdims=True)
