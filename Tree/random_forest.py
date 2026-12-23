"""Random Forest classifier implementation."""

import numpy as np
from typing import Optional

from Core.model import TreeModel, class_indices
from Core.tensor import Tensor
from Tree.decision_tree import DecisionTreeClassifier


class RandomForestClassifier(TreeModel):
	"""Random Forest Classifier.
	
	Ensemble of decision trees trained on bootstrap samples with random feature subsampling.
	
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
		Number of features to consider when splitting:
		- 'sqrt': sqrt(n_features)
		- 'log2': log2(n_features)
		- int: exactly this many features
	criterion : str, default='gini'
		Splitting criterion: 'gini' or 'entropy'.
	random_state : int, optional
		Random seed for reproducibility.
	bootstrap : bool, default=True
		Whether to use bootstrap sampling.
	"""

	def __init__(
		self,
		n_trees: int = 100,
		max_depth: Optional[int] = None,
		min_samples_split: int = 2,
		min_samples_leaf: int = 1,
		max_features: str | int = "sqrt",
		criterion: str = "gini",
		split_strategy: str = "quantile",
		max_split_candidates: int = 128,
		random_state: Optional[int] = None,
		bootstrap: bool = True,
	):
		super().__init__()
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
		
		self.trees: list[DecisionTreeClassifier] = []
		self.feature_indices_per_tree: list[np.ndarray] = []
		self.classes_: Optional[np.ndarray] = None
		self.n_classes_: int = 0

	def fit(self, x: Tensor, y: Tensor) -> "RandomForestClassifier":
		"""Fit the random forest on training data.
		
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
		labels, self.n_classes_ = class_indices(y.numpy())
		self.classes_ = np.arange(self.n_classes_)
		self.trees = []
		self.feature_indices_per_tree = []
		
		# Without a seed, the forest follows np.random.seed like the rest of the library.
		rng = np.random if self.random_state is None else np.random.RandomState(self.random_state)
		
		n_samples, n_features = x_data.shape
		
		# Determine number of features to use
		if isinstance(self.max_features, int):
			n_features_per_tree = self.max_features
		elif self.max_features == "sqrt":
			n_features_per_tree = max(1, int(np.sqrt(n_features)))
		elif self.max_features == "log2":
			n_features_per_tree = max(1, int(np.log2(n_features)))
		else:
			raise ValueError(f"max_features must be int, 'sqrt', or 'log2', got {self.max_features}")
		
		# Train each tree
		log_step = max(1, self.n_trees // 10)
		for tree_idx in range(self.n_trees):
			if tree_idx % log_step == 0:
				print(f"Training tree {tree_idx + 1}/{self.n_trees}...")
			# Bootstrap sampling
			if self.bootstrap:
				sample_indices = rng.choice(n_samples, size=n_samples, replace=True)
			else:
				sample_indices = np.arange(n_samples)
			
			x_boot = x_data[sample_indices]
			y_boot = labels[sample_indices]
			
			# Random feature selection
			feature_indices = rng.choice(n_features, size=n_features_per_tree, replace=False)
			x_boot_subset = x_boot[:, feature_indices]
			
			# Train tree on bootstrap sample with feature subset
			tree = DecisionTreeClassifier(
				max_depth=self.max_depth,
				min_samples_split=self.min_samples_split,
				min_samples_leaf=self.min_samples_leaf,
				criterion=self.criterion,
				split_strategy=self.split_strategy,
				max_split_candidates=self.max_split_candidates,
				random_state=self.random_state,
			)
			tree.fit(Tensor(x_boot_subset), Tensor(y_boot.reshape(-1, 1)), n_classes=self.n_classes_)
			
			self.trees.append(tree)
			self.feature_indices_per_tree.append(feature_indices)
		
		self._mark_fitted()
		return self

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
		n_samples = len(x_data)
		
		# Aggregate predictions from all trees
		proba_sum = np.zeros((n_samples, self.n_classes_), dtype=np.float32)
		
		for tree, feature_indices in zip(self.trees, self.feature_indices_per_tree):
			# Use only the features that were used during training
			x_subset = x_data[:, feature_indices]
			tree_proba = tree.predict_proba(Tensor(x_subset)).numpy()
			proba_sum += tree_proba
		
		# Average predictions across trees
		proba = proba_sum / self.n_trees
		
		return Tensor(proba)

	def feature_importance(self) -> np.ndarray:
		"""Calculate feature importances (not implemented yet).
		
		Returns
		-------
		np.ndarray
			Feature importance scores.
		"""
		
		raise NotImplementedError("Feature importance is not yet implemented")
