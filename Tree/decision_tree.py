"""Decision tree classifier implementation (CART algorithm)."""

import numpy as np
from typing import Optional

from Core.model import TreeModel
from Core.tensor import Tensor


class TreeNode:
	"""Node in the decision tree."""

	def __init__(self):
		self.feature_index: Optional[int] = None  # Index of feature to split on
		self.threshold: Optional[float] = None     # Threshold value for the split
		self.left: Optional["TreeNode"] = None     # Left child (feature <= threshold)
		self.right: Optional["TreeNode"] = None    # Right child (feature > threshold)
		self.class_counts: Optional[np.ndarray] = None  # Class distribution at leaf
		self.is_leaf: bool = False


class DecisionTreeClassifier(TreeModel):
	"""Decision Tree Classifier using CART (Classification and Regression Trees) algorithm.
	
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
	random_state : int, optional
		Random seed for reproducibility.
	"""

	def __init__(
		self,
		max_depth: Optional[int] = None,
		min_samples_split: int = 2,
		min_samples_leaf: int = 1,
		criterion: str = "gini",
		split_strategy: str = "quantile",
		max_split_candidates: int = 128,
		random_state: Optional[int] = None,
	):
		super().__init__()
		self.max_depth = max_depth
		self.min_samples_split = min_samples_split
		self.min_samples_leaf = min_samples_leaf
		
		if criterion not in ("gini", "entropy"):
			raise ValueError(f"criterion must be 'gini' or 'entropy', got {criterion}")
		self.criterion = criterion

		if split_strategy not in ("quantile", "unique"):
			raise ValueError(
				f"split_strategy must be 'quantile' or 'unique', got {split_strategy}"
			)
		if max_split_candidates < 2:
			raise ValueError("max_split_candidates must be >= 2")
		self.split_strategy = split_strategy
		self.max_split_candidates = max_split_candidates
		
		self.random_state = random_state
		if random_state is not None:
			np.random.seed(random_state)
		
		self.root: Optional[TreeNode] = None
		self.classes_: Optional[np.ndarray] = None
		self.n_classes_: int = 0

	def fit(self, x: Tensor, y: Tensor) -> "DecisionTreeClassifier":
		"""Fit the decision tree on training data.
		
		Parameters
		----------
		x : Tensor
			Training features of shape (n_samples, n_features)
		y : Tensor
			Training targets, one-hot encoded of shape (n_samples, n_classes)
		
		Returns
		-------
		self
		"""
		
		x_data = x.numpy()
		y_data = y.numpy()
		
		# Handle one-hot encoded targets
		if y_data.ndim == 2 and y_data.shape[1] > 1:
			class_indices = np.argmax(y_data, axis=1)
		else:
			class_indices = y_data.flatten().astype(int)
		
		self.classes_ = np.unique(class_indices)
		self.n_classes_ = len(self.classes_)
		
		self.root = self._build_tree(x_data, class_indices, depth=0)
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

	def _build_tree(
		self,
		x: np.ndarray,
		y: np.ndarray,
		depth: int,
	) -> TreeNode:
		"""Recursively build the decision tree."""
		
		node = TreeNode()
		n_samples = len(y)
		
		# Create class distribution for this node
		class_counts = np.bincount(y, minlength=self.n_classes_)
		node.class_counts = class_counts
		
		# Stop conditions
		if (
			n_samples < self.min_samples_split
			or len(np.unique(y)) == 1
			or (self.max_depth is not None and depth >= self.max_depth)
		):
			node.is_leaf = True
			return node
		
		# Find best split
		best_gain = 0.0
		best_feature = None
		best_threshold = None
		
		n_features = x.shape[1]
		parent_impurity = self._impurity(y)
		
		for feature_idx in range(n_features):
			feature_values = x[:, feature_idx]
			split_candidates = self._get_split_candidates(feature_values)
			if split_candidates.size <= 1:
				continue
			
			# Try splitting at each candidate threshold.
			for threshold in split_candidates:
				left_mask = feature_values <= threshold
				right_mask = ~left_mask
				
				n_left = np.sum(left_mask)
				n_right = np.sum(right_mask)
				
				# Check minimum samples constraint
				if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
					continue
				
				# Calculate information gain
				left_impurity = self._impurity(y[left_mask])
				right_impurity = self._impurity(y[right_mask])
				
				weighted_impurity = (n_left * left_impurity + n_right * right_impurity) / n_samples
				gain = parent_impurity - weighted_impurity
				
				if gain > best_gain:
					best_gain = gain
					best_feature = feature_idx
					best_threshold = threshold
		
		# If no good split found, make leaf
		if best_feature is None:
			node.is_leaf = True
			return node
		
		# Create split
		node.feature_index = best_feature
		node.threshold = best_threshold
		node.is_leaf = False
		
		left_mask = x[:, best_feature] <= best_threshold
		node.left = self._build_tree(x[left_mask], y[left_mask], depth + 1)
		node.right = self._build_tree(x[~left_mask], y[~left_mask], depth + 1)
		
		return node

	def _impurity(self, y: np.ndarray) -> float:
		"""Calculate Gini impurity or entropy."""
		
		class_counts = np.bincount(y, minlength=self.n_classes_)
		probabilities = class_counts / len(y)
		
		if self.criterion == "gini":
			return 1.0 - np.sum(probabilities ** 2)
		else:  # entropy
			# Avoid log(0)
			probabilities = probabilities[probabilities > 0]
			return -np.sum(probabilities * np.log2(probabilities))

	def predict(self, x: Tensor) -> Tensor:
		"""Predict class indices for samples.
		
		Parameters
		----------
		x : Tensor
			Input features of shape (n_samples, n_features)
		
		Returns
		-------
		Tensor
			Predicted class indices, one-hot encoded of shape (n_samples, n_classes)
		"""
		
		if not self.is_fitted:
			raise ValueError("Model has not been fitted yet. Call fit() first.")
		
		proba = self.predict_proba(x)
		class_indices = np.argmax(proba.numpy(), axis=1)
		
		# Return one-hot encoded predictions
		one_hot = np.zeros((len(class_indices), self.n_classes_), dtype=np.float32)
		one_hot[np.arange(len(class_indices)), class_indices] = 1.0
		return Tensor(one_hot)

	def predict_proba(self, x: Tensor) -> Tensor:
		"""Predict class probabilities for samples.
		
		Parameters
		----------
		x : Tensor
			Input features of shape (n_samples, n_features)
		
		Returns
		-------
		Tensor
			Class probabilities of shape (n_samples, n_classes)
		"""
		
		if not self.is_fitted:
			raise ValueError("Model has not been fitted yet. Call fit() first.")
		
		x_data = x.numpy()
		probabilities = np.zeros((len(x_data), self.n_classes_), dtype=np.float32)
		
		for i, sample in enumerate(x_data):
			leaf = self._traverse_tree(self.root, sample)
			# Normalize class counts to probabilities
			class_counts = leaf.class_counts
			probabilities[i] = class_counts / np.sum(class_counts)
		
		return Tensor(probabilities)

	def _traverse_tree(self, node: TreeNode, sample: np.ndarray) -> TreeNode:
		"""Traverse tree to find leaf for a sample."""
		
		if node.is_leaf:
			return node
		
		if sample[node.feature_index] <= node.threshold:
			return self._traverse_tree(node.left, sample)
		else:
			return self._traverse_tree(node.right, sample)
