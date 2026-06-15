"""Regression tree implementation for boosting-style models."""

import numpy as np
from typing import Optional

from Core.model import TreeModel
from Core.tensor import Tensor


class RegressionTreeNode:
	"""Node in a regression tree."""

	def __init__(self):
		self.feature_index: Optional[int] = None
		self.threshold: Optional[float] = None
		self.left: Optional["RegressionTreeNode"] = None
		self.right: Optional["RegressionTreeNode"] = None
		self.value: Optional[float] = None
		self.is_leaf: bool = False


class RegressionTreeRegressor(TreeModel):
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
		Random seed for reproducibility.
	"""

	def __init__(
		self,
		max_depth: Optional[int] = None,
		min_samples_split: int = 2,
		min_samples_leaf: int = 1,
		split_strategy: str = "quantile",
		max_split_candidates: int = 128,
		l2_regularization: float = 0.0,
		random_state: Optional[int] = None,
	):
		super().__init__()
		self.max_depth = max_depth
		self.min_samples_split = min_samples_split
		self.min_samples_leaf = min_samples_leaf

		if split_strategy not in ("quantile", "unique"):
			raise ValueError(
				f"split_strategy must be 'quantile' or 'unique', got {split_strategy}"
			)
		if max_split_candidates < 2:
			raise ValueError("max_split_candidates must be >= 2")
		if l2_regularization < 0:
			raise ValueError("l2_regularization must be >= 0")

		self.split_strategy = split_strategy
		self.max_split_candidates = max_split_candidates
		self.l2_regularization = l2_regularization
		self.random_state = random_state
		if random_state is not None:
			np.random.seed(random_state)

		self.root: Optional[RegressionTreeNode] = None

	def fit(self, x: Tensor, y: Tensor) -> "RegressionTreeRegressor":
		"""Fit the regression tree on training data."""

		x_data = x.numpy()
		y_data = y.numpy()
		if y_data.ndim == 2:
			if y_data.shape[1] != 1:
				raise ValueError("RegressionTreeRegressor expects scalar targets")
			y_data = y_data[:, 0]
		else:
			y_data = y_data.reshape(-1)

		self.root = self._build_tree(x_data, y_data.astype(np.float32), depth=0)
		self._mark_fitted()
		return self

	def _get_split_candidates(self, feature_values: np.ndarray) -> np.ndarray:
		"""Get candidate thresholds for a feature based on split strategy."""

		unique_values = np.unique(feature_values)
		if unique_values.size <= 1:
			return unique_values

		if self.split_strategy == "unique" or unique_values.size <= self.max_split_candidates:
			return unique_values

		quantiles = np.linspace(0.0, 1.0, self.max_split_candidates, dtype=float)
		candidates = np.quantile(feature_values, quantiles)
		return np.unique(candidates)

	def _build_tree(self, x: np.ndarray, y: np.ndarray, depth: int) -> RegressionTreeNode:
		"""Recursively build the regression tree."""

		node = RegressionTreeNode()
		n_samples = len(y)
		node.value = self._leaf_value(y)

		if (
			n_samples < self.min_samples_split
			or np.allclose(y, y[0])
			or (self.max_depth is not None and depth >= self.max_depth)
		):
			node.is_leaf = True
			return node

		best_gain = 0.0
		best_feature = None
		best_threshold = None
		parent_error = self._squared_error(y)

		for feature_idx in range(x.shape[1]):
			feature_values = x[:, feature_idx]
			split_candidates = self._get_split_candidates(feature_values)
			if split_candidates.size <= 1:
				continue

			for threshold in split_candidates:
				left_mask = feature_values <= threshold
				right_mask = ~left_mask

				n_left = np.sum(left_mask)
				n_right = np.sum(right_mask)
				if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
					continue

				left_error = self._squared_error(y[left_mask])
				right_error = self._squared_error(y[right_mask])
				weighted_error = (n_left * left_error + n_right * right_error) / n_samples
				gain = parent_error - weighted_error

				if gain > best_gain:
					best_gain = gain
					best_feature = feature_idx
					best_threshold = threshold

		if best_feature is None:
			node.is_leaf = True
			return node

		node.feature_index = best_feature
		node.threshold = float(best_threshold)
		left_mask = x[:, best_feature] <= best_threshold
		node.left = self._build_tree(x[left_mask], y[left_mask], depth + 1)
		node.right = self._build_tree(x[~left_mask], y[~left_mask], depth + 1)
		return node

	def _leaf_value(self, y: np.ndarray) -> float:
		"""Compute the scalar prediction stored in a leaf."""

		return float(np.mean(y) / (1.0 + self.l2_regularization))

	def _squared_error(self, y: np.ndarray) -> float:
		"""Calculate mean squared error around the leaf value."""

		leaf_value = self._leaf_value(y)
		return float(np.mean((y - leaf_value) ** 2))

	def predict(self, x: Tensor) -> Tensor:
		"""Predict scalar values for samples."""

		if not self.is_fitted:
			raise ValueError("Model has not been fitted yet. Call fit() first.")

		x_data = x.numpy()
		predictions = np.zeros((len(x_data), 1), dtype=np.float32)
		for index, sample in enumerate(x_data):
			leaf = self._traverse_tree(self.root, sample)
			predictions[index, 0] = leaf.value
		return Tensor(predictions)

	def _traverse_tree(self, node: RegressionTreeNode, sample: np.ndarray) -> RegressionTreeNode:
		"""Traverse tree to find leaf for a sample."""

		if node.is_leaf:
			return node

		if sample[node.feature_index] <= node.threshold:
			return self._traverse_tree(node.left, sample)
		return self._traverse_tree(node.right, sample)