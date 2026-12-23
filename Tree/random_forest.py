"""Random forest classifier."""

import numpy as np

from Core.model import Estimator, class_indices, one_hot
from Core.tensor import Tensor
from Tree.decision_tree import DecisionTreeClassifier


class RandomForestClassifier(Estimator):
    """Ensemble of decision trees, each trained on random samples and random features.

    Parameters
    ----------
    n_trees : int, default=100
        Number of trees in the forest.
    max_depth : int, optional
        Maximum depth of each tree. None means unlimited.
    min_samples_split : int, default=2
        Minimum number of samples to split a node.
    min_samples_leaf : int, default=1
        Minimum number of samples in a leaf node.
    max_features : str or int, default='sqrt'
        Number of features given to each tree:
        - 'sqrt': sqrt(n_features)
        - 'log2': log2(n_features)
        - int: exactly this many features
    criterion : str, default='gini'
        Splitting criterion: 'gini' or 'entropy'.
    split_strategy : str, default='quantile'
        Threshold candidate generation strategy: 'quantile' or 'unique'.
    max_split_candidates : int, default=128
        Maximum number of thresholds tested for each feature when using quantiles.
    random_state : int, optional
        Random seed for reproducibility. Without it, follows ``np.random.seed``.
    bootstrap : bool, default=True
        Whether to use bootstrap sampling.
    verbose : bool, default=False
        Whether to print the progress of the training.
    """

    def __init__(
        self,
        n_trees: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: str | int = "sqrt",
        criterion: str = "gini",
        split_strategy: str = "quantile",
        max_split_candidates: int = 128,
        random_state: int | None = None,
        bootstrap: bool = True,
        verbose: bool = False,
    ):
        super().__init__()
        if n_trees < 1:
            raise ValueError("n_trees must be >= 1")

        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.criterion = criterion
        self.split_strategy = split_strategy
        self.max_split_candidates = max_split_candidates
        self.random_state = random_state
        self.bootstrap = bootstrap
        self.verbose = verbose

        self.trees: list[DecisionTreeClassifier] = []
        self.feature_indices_per_tree: list[np.ndarray] = []
        self.classes_: np.ndarray | None = None
        self.n_classes_ = 0

    def fit(self, x: Tensor, y: Tensor) -> "RandomForestClassifier":
        """Fit the forest on features of shape (n_samples, n_features) and classes (one-hot or integers)."""

        data = x.numpy()
        labels, self.n_classes_ = class_indices(y.numpy())
        self.classes_ = np.arange(self.n_classes_)
        self.trees = []
        self.feature_indices_per_tree = []

        n_samples, n_features = data.shape
        n_features_per_tree = self._count_features(n_features)
        rng = np.random if self.random_state is None else np.random.RandomState(self.random_state)

        log_step = max(1, self.n_trees // 10)
        for tree_index in range(self.n_trees):
            if self.verbose and tree_index % log_step == 0:
                print(f"Training tree {tree_index + 1}/{self.n_trees}...")

            if self.bootstrap:
                sample_indices = rng.choice(n_samples, size=n_samples, replace=True)
            else:
                sample_indices = np.arange(n_samples)
            feature_indices = rng.choice(n_features, size=n_features_per_tree, replace=False)

            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                criterion=self.criterion,
                split_strategy=self.split_strategy,
                max_split_candidates=self.max_split_candidates,
                random_state=self.random_state,
            )
            tree.fit(
                Tensor(data[sample_indices][:, feature_indices]),
                Tensor(labels[sample_indices]),
                n_classes=self.n_classes_,
            )
            self.trees.append(tree)
            self.feature_indices_per_tree.append(feature_indices)

        self._mark_fitted()
        return self

    def _count_features(self, n_features: int) -> int:
        """Number of features given to each tree."""

        if isinstance(self.max_features, int):
            return self.max_features
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if self.max_features == "log2":
            return max(1, int(np.log2(n_features)))
        raise ValueError(f"max_features must be int, 'sqrt', or 'log2', got {self.max_features}")

    def predict_proba(self, x: Tensor) -> Tensor:
        """Class probabilities of shape (n_samples, n_classes): the average of all the trees."""

        self._check_fitted()
        data = x.numpy()
        total = np.zeros((len(data), self.n_classes_), dtype=np.float32)
        for tree, feature_indices in zip(self.trees, self.feature_indices_per_tree):
            total += tree.predict_proba(Tensor(data[:, feature_indices])).numpy()
        return Tensor(total / self.n_trees)

    def predict(self, x: Tensor) -> Tensor:
        """Predicted classes, one-hot encoded."""

        return Tensor(one_hot(np.argmax(self.predict_proba(x).numpy(), axis=1), self.n_classes_))
