"""Test tree-based models (Decision Tree and Random Forest)."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from Core.tensor import Tensor
from Data.dataset import Dataset
from Tree.decision_tree import DecisionTreeClassifier
from Tree.random_forest import RandomForestClassifier


def test_decision_tree_fit_and_predict():
	"""Test basic Decision Tree training and prediction."""
	
	# Simple dataset: 2 features, 2 classes
	np.random.seed(42)
	x_data = np.random.randn(100, 2).astype(np.float32)
	# Simple rule: class 0 if x1 > 0, class 1 otherwise
	y_data = (x_data[:, 0] > 0).astype(int)
	
	# One-hot encode
	y_one_hot = np.eye(2)[y_data]
	
	dt = DecisionTreeClassifier(max_depth=5, criterion='gini', random_state=42)
	dt.fit(Tensor(x_data), Tensor(y_one_hot))
	
	assert dt.is_fitted, "Tree should be marked as fitted"
	assert dt.n_classes_ == 2
	
	# Predict on same data
	y_pred = dt.predict(Tensor(x_data))
	y_pred_proba = dt.predict_proba(Tensor(x_data))
	
	assert y_pred.shape == (100, 2), f"Expected shape (100, 2), got {y_pred.shape}"
	assert y_pred_proba.shape == (100, 2), f"Expected shape (100, 2), got {y_pred_proba.shape}"
	
	# Check that predictions are one-hot encoded
	assert np.allclose(np.sum(y_pred.numpy(), axis=1), 1.0), "Predictions should be one-hot"
	
	print("✓ Decision Tree fit and predict works")


def test_decision_tree_criterion_entropy():
	"""Test Decision Tree with entropy criterion."""
	
	np.random.seed(42)
	x_data = np.random.randn(80, 3).astype(np.float32)
	y_data = (x_data[:, 0] + x_data[:, 1] > 0).astype(int)
	y_one_hot = np.eye(2)[y_data]
	
	dt = DecisionTreeClassifier(max_depth=4, criterion='entropy', random_state=42)
	dt.fit(Tensor(x_data), Tensor(y_one_hot))
	
	y_pred = dt.predict(Tensor(x_data))
	assert y_pred.shape == (80, 2)
	
	print("✓ Decision Tree with entropy criterion works")


def test_random_forest_fit_and_predict():
	"""Test basic Random Forest training and prediction."""
	
	np.random.seed(42)
	x_data = np.random.randn(150, 4).astype(np.float32)
	y_data = ((x_data[:, 0] + x_data[:, 1]) > 0).astype(int)
	y_one_hot = np.eye(2)[y_data]
	
	rf = RandomForestClassifier(
		n_trees=10,
		max_depth=5,
		max_features='sqrt',
		random_state=42
	)
	rf.fit(Tensor(x_data), Tensor(y_one_hot))
	
	assert rf.is_fitted, "Forest should be marked as fitted"
	assert len(rf.trees) == 10, "Should have 10 trees"
	assert rf.n_classes_ == 2
	
	y_pred = rf.predict(Tensor(x_data))
	y_pred_proba = rf.predict_proba(Tensor(x_data))
	
	assert y_pred.shape == (150, 2)
	assert y_pred_proba.shape == (150, 2)
	
	# Check probabilities sum to 1
	assert np.allclose(np.sum(y_pred_proba.numpy(), axis=1), 1.0)
	
	print("✓ Random Forest fit and predict works")


def test_random_forest_multiclass():
	"""Test Random Forest with 3 classes."""
	
	np.random.seed(42)
	x_data = np.random.randn(200, 5).astype(np.float32)
	# Create 3 classes based on x1: [0, 100), [100, 133), [133, 200)
	combined = x_data[:, 0] + x_data[:, 1]
	y_data = np.digitize(combined, bins=[0.0, 1.0]) 
	y_data = np.minimum(y_data, 2)  # Ensure at most 3 classes: 0, 1, 2
	y_one_hot = np.eye(3)[y_data]
	
	rf = RandomForestClassifier(
		n_trees=5,
		max_depth=4,
		max_features='log2',
		random_state=42,
		criterion='entropy'
	)
	rf.fit(Tensor(x_data), Tensor(y_one_hot))
	
	assert rf.n_classes_ == 3
	
	y_pred = rf.predict(Tensor(x_data))
	assert y_pred.shape == (200, 3)
	
	print("✓ Random Forest multiclass works")


def test_decision_tree_unfitted_error():
	"""Test that prediction raises error on unfitted tree."""
	
	x_data = np.random.randn(10, 2).astype(np.float32)
	dt = DecisionTreeClassifier()
	
	try:
		dt.predict(Tensor(x_data))
		assert False, "Should raise ValueError for unfitted tree"
	except ValueError as e:
		assert "not been fitted" in str(e)
		print("✓ Decision Tree unfitted error works")


def test_random_forest_bootstrap():
	"""Test that random forest can work without bootstrap."""
	
	np.random.seed(42)
	x_data = np.random.randn(120, 3).astype(np.float32)
	y_data = (x_data[:, 0] > 0).astype(int)
	y_one_hot = np.eye(2)[y_data]
	
	rf = RandomForestClassifier(
		n_trees=5,
		max_depth=4,
		random_state=42,
		bootstrap=False
	)
	rf.fit(Tensor(x_data), Tensor(y_one_hot))
	
	y_pred = rf.predict(Tensor(x_data))
	assert y_pred.shape == (120, 2)
	
	print("✓ Random Forest without bootstrap works")


if __name__ == "__main__":
	print("Testing tree-based models...\n")
	test_decision_tree_fit_and_predict()
	test_decision_tree_criterion_entropy()
	test_decision_tree_unfitted_error()
	test_random_forest_fit_and_predict()
	test_random_forest_multiclass()
	test_random_forest_bootstrap()
	print("\n✅ All tree model tests passed!")
