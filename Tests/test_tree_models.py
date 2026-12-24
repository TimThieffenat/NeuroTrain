"""Tests for tree-based models (Decision Tree and Random Forest)."""

import numpy as np
import pytest

from Core.tensor import Tensor
from Tree.decision_tree import DecisionTreeClassifier
from Tree.random_forest import RandomForestClassifier
from Tree.regression_tree import RegressionTreeRegressor
from Tree.xgboost import XGBoostClassifier


def _binary_dataset(n_samples: int, n_features: int) -> tuple[Tensor, Tensor]:
    x_data = np.random.randn(n_samples, n_features).astype(np.float32)
    y_idx = (x_data[:, 0] > 0).astype(int)
    y_one_hot = np.eye(2, dtype=np.float32)[y_idx]
    return Tensor(x_data), Tensor(y_one_hot)


def test_decision_tree_fit_and_predict_shapes_and_one_hot_output():
    x, y = _binary_dataset(n_samples=100, n_features=2)
    tree = DecisionTreeClassifier(max_depth=5, criterion="gini", random_state=42)

    tree.fit(x, y)
    y_pred = tree.predict(x).numpy()
    y_pred_proba = tree.predict_proba(x).numpy()

    assert tree.is_fitted
    assert tree.n_classes_ == 2
    assert y_pred.shape == (100, 2)
    assert y_pred_proba.shape == (100, 2)
    np.testing.assert_allclose(np.sum(y_pred, axis=1), np.ones(100))


def test_decision_tree_supports_entropy_criterion():
    x_data = np.random.randn(80, 3).astype(np.float32)
    y_idx = (x_data[:, 0] + x_data[:, 1] > 0).astype(int)
    y = Tensor(np.eye(2, dtype=np.float32)[y_idx])
    tree = DecisionTreeClassifier(max_depth=4, criterion="entropy", random_state=42)

    tree.fit(Tensor(x_data), y)
    y_pred = tree.predict(Tensor(x_data))

    assert y_pred.shape == (80, 2)


def test_decision_tree_predict_before_fit_raises_value_error():
    tree = DecisionTreeClassifier()

    with pytest.raises(ValueError, match="not been fitted"):
        tree.predict(Tensor(np.random.randn(10, 2).astype(np.float32)))


def test_random_forest_fit_and_predict_produce_valid_probabilities():
    x_data = np.random.randn(150, 4).astype(np.float32)
    y_idx = (x_data[:, 0] + x_data[:, 1] > 0).astype(int)
    y = Tensor(np.eye(2, dtype=np.float32)[y_idx])

    forest = RandomForestClassifier(n_trees=6, max_depth=5, max_features="sqrt", random_state=42)
    forest.fit(Tensor(x_data), y)

    y_pred = forest.predict(Tensor(x_data))
    y_pred_proba = forest.predict_proba(Tensor(x_data)).numpy()

    assert forest.is_fitted
    assert len(forest.trees) == 6
    assert y_pred.shape == (150, 2)
    assert y_pred_proba.shape == (150, 2)
    np.testing.assert_allclose(np.sum(y_pred_proba, axis=1), np.ones(150), atol=1e-6)


def test_random_forest_supports_multiclass():
    x_data = np.random.randn(200, 5).astype(np.float32)
    combined = x_data[:, 0] + x_data[:, 1]
    y_idx = np.minimum(np.digitize(combined, bins=[0.0, 1.0]), 2)
    y = Tensor(np.eye(3, dtype=np.float32)[y_idx])

    forest = RandomForestClassifier(
        n_trees=5,
        max_depth=4,
        max_features="log2",
        random_state=42,
        criterion="entropy",
    )
    forest.fit(Tensor(x_data), y)

    y_pred = forest.predict(Tensor(x_data))

    assert forest.n_classes_ == 3
    assert y_pred.shape == (200, 3)


def test_random_forest_without_bootstrap_still_predicts():
    x, y = _binary_dataset(n_samples=120, n_features=3)
    forest = RandomForestClassifier(n_trees=5, max_depth=4, random_state=42, bootstrap=False)

    forest.fit(x, y)
    y_pred = forest.predict(x)

    assert y_pred.shape == (120, 2)


def test_random_forest_predict_before_fit_raises_value_error():
    forest = RandomForestClassifier(n_trees=3, random_state=1)

    with pytest.raises(ValueError, match="not been fitted"):
        forest.predict(Tensor(np.random.randn(8, 2).astype(np.float32)))


def test_random_forest_rejects_invalid_max_features_value():
    x, y = _binary_dataset(n_samples=40, n_features=4)
    forest = RandomForestClassifier(n_trees=2, max_features="invalid")

    with pytest.raises(ValueError, match="max_features"):
        forest.fit(x, y)


def test_regression_tree_fits_piecewise_targets():
    x_data = np.linspace(-1.0, 1.0, 80, dtype=np.float32).reshape(-1, 1)
    y_data = np.where(x_data[:, 0] <= 0.0, -2.0, 3.0).astype(np.float32).reshape(-1, 1)

    tree = RegressionTreeRegressor(max_depth=2, split_strategy="unique")
    tree.fit(Tensor(x_data), Tensor(y_data))
    predictions = tree.predict(Tensor(x_data)).numpy()

    assert tree.is_fitted
    assert predictions.shape == (80, 1)
    np.testing.assert_allclose(predictions[:40], -2.0, atol=1e-5)
    np.testing.assert_allclose(predictions[40:], 3.0, atol=1e-5)


def test_regression_tree_predict_before_fit_raises_value_error():
    tree = RegressionTreeRegressor()

    with pytest.raises(ValueError, match="not been fitted"):
        tree.predict(Tensor(np.random.randn(6, 2).astype(np.float32)))


def test_xgboost_classifier_fit_and_predict_produce_probabilities():
    x, y = _binary_dataset(n_samples=160, n_features=3)
    model = XGBoostClassifier(
        n_rounds=12,
        learning_rate=0.3,
        max_depth=2,
        subsample=0.9,
        split_strategy="unique",
        random_state=7,
    )

    model.fit(x, y)
    predictions = model.predict(x).numpy()
    probabilities = model.predict_proba(x).numpy()

    assert model.is_fitted
    assert len(model.boosters_) == 2
    assert all(len(class_boosters) == 12 for class_boosters in model.boosters_)
    assert predictions.shape == (160, 2)
    assert probabilities.shape == (160, 2)
    np.testing.assert_allclose(np.sum(probabilities, axis=1), np.ones(160), atol=1e-6)


def test_xgboost_classifier_supports_multiclass():
    x_data = np.random.randn(180, 4).astype(np.float32)
    combined = x_data[:, 0] + 0.5 * x_data[:, 1] - x_data[:, 2]
    y_idx = np.minimum(np.digitize(combined, bins=[-0.5, 0.5]), 2)
    y = Tensor(np.eye(3, dtype=np.float32)[y_idx])

    model = XGBoostClassifier(
        n_rounds=10,
        learning_rate=0.2,
        max_depth=2,
        subsample=1.0,
        split_strategy="unique",
        random_state=11,
    )
    model.fit(Tensor(x_data), y)

    predictions = model.predict(Tensor(x_data)).numpy()
    probabilities = model.predict_proba(Tensor(x_data)).numpy()

    assert model.n_classes_ == 3
    assert predictions.shape == (180, 3)
    assert probabilities.shape == (180, 3)
    np.testing.assert_allclose(np.sum(probabilities, axis=1), np.ones(180), atol=1e-6)


def test_xgboost_predict_before_fit_raises_value_error():
    model = XGBoostClassifier(n_rounds=2)

    with pytest.raises(ValueError, match="not been fitted"):
        model.predict(Tensor(np.random.randn(5, 2).astype(np.float32)))


def test_xgboost_first_leaves_follow_the_newton_step():
    # Two classes with as many samples: probabilities 0.5, gradients +-0.5, hessians 0.5.
    x = Tensor(np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]).reshape(-1, 1))
    y = Tensor(np.array([0, 0, 0, 1, 1, 1]))
    model = XGBoostClassifier(n_rounds=1, learning_rate=0.5, l2_regularization=1.0).fit(x, y)

    root = model.boosters_[0][0].root
    assert (root.feature_index, root.threshold) == (0, 0.0)
    assert np.isclose(root.left.value, 1.5 / 2.5) and np.isclose(root.right.value, -1.5 / 2.5)
    gap = 2 * 0.5 * 1.5 / 2.5
    assert np.isclose(model.predict_proba(x).numpy()[0, 0], 1 / (1 + np.exp(-gap)))


def test_xgboost_splits_like_a_search_through_every_threshold():
    rng = np.random.default_rng(4)
    x_data = rng.integers(0, 6, size=(150, 3)).astype(float)
    x_data[rng.random(x_data.shape) < 0.1] = np.nan
    y_idx = (np.nan_to_num(x_data[:, 1], nan=9) + rng.normal(size=150) > 3).astype(int)
    model = XGBoostClassifier(n_rounds=1, max_depth=1, min_samples_leaf=5).fit(Tensor(x_data), Tensor(y_idx))

    share = np.mean(y_idx == 0)
    gradients, hessian = (y_idx == 0) - share, 2 * share * (1 - share)
    best = max(
        (gradients[side].sum() ** 2 / (hessian * side.sum() + 1) + gradients[~side].sum() ** 2 / (hessian * (~side).sum() + 1), feature, value)
        for feature in range(3)
        for value in range(6)
        for side in [x_data[:, feature] <= value]
        if min(side.sum(), (~side).sum()) >= 5
    )
    root = model.boosters_[0][0].root
    assert (root.feature_index, root.threshold) == best[1:]


def test_xgboost_min_child_weight_stops_small_leaves():
    x, y = Tensor(np.arange(20.0).reshape(-1, 1)), Tensor(np.arange(20) % 2)
    tree = XGBoostClassifier(n_rounds=1, max_depth=None, min_child_weight=2.0).fit(x, y).boosters_[0][0]
    assert all(len(rows) * 0.5 >= 2.0 for rows, _ in tree._leaves(x.numpy()))
    with pytest.raises(ValueError, match="min_child_weight"):
        XGBoostClassifier(min_child_weight=-1)
