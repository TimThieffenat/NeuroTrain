"""Tests for class-weight utilities and weighted loss behavior."""

import numpy as np
import pytest

from Core.loss import categorical_cross_entropy, compute_class_weights
from Core.tensor import Tensor


def test_compute_class_weights_balanced_values_match_formula():
    y_true = Tensor(
        np.array(
            [
                [1, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
            ],
            dtype=np.float32,
        )
    )

    weights = compute_class_weights(y_true, method="balanced")

    np.testing.assert_allclose(weights, np.array([2 / 3, 4 / 3, 4 / 3], dtype=np.float32), rtol=1e-5)


def test_compute_class_weights_inverse_frequency_values_match_formula():
    y_true = Tensor(
        np.array(
            [
                [1, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
            ],
            dtype=np.float32,
        )
    )

    weights = compute_class_weights(y_true, method="inverse_freq")

    np.testing.assert_allclose(weights, np.array([0.5, 1.0, 1.0], dtype=np.float32), rtol=1e-5)


def test_categorical_cross_entropy_with_weights_differs_from_unweighted():
    y_true = Tensor(
        np.array(
            [
                [1, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
            ],
            dtype=np.float32,
        )
    )
    y_pred = Tensor(
        np.array(
            [
                [0.8, 0.1, 0.1],
                [0.7, 0.2, 0.1],
                [0.3, 0.6, 0.1],
                [0.3, 0.1, 0.6],
            ],
            dtype=np.float32,
        )
    )

    unweighted = float(categorical_cross_entropy(y_true, y_pred).numpy())
    balanced_weights = compute_class_weights(y_true, method="balanced")
    weighted = float(categorical_cross_entropy(y_true, y_pred, class_weights=balanced_weights).numpy())

    assert not np.isclose(unweighted, weighted)


def test_compute_class_weights_accepts_numpy_input():
    y_true_np = np.array(
        [
            [1, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )

    weights = compute_class_weights(y_true_np, method="balanced")

    assert weights.shape == (3,)
    assert np.all(weights > 0)


def test_class_weights_extreme_imbalance_assigns_higher_rare_class_weight():
    y_true = Tensor(
        np.vstack(
            [np.array([[1, 0]], dtype=np.float32) for _ in range(100)]
            + [np.array([[0, 1]], dtype=np.float32)]
        )
    )

    weights = compute_class_weights(y_true, method="balanced")

    assert weights[1] > weights[0]


def test_compute_class_weights_rejects_unknown_method():
    y_true = Tensor(np.array([[1, 0], [0, 1]], dtype=np.float32))

    with pytest.raises(ValueError, match="Unknown method"):
        compute_class_weights(y_true, method="unknown")


def test_compute_class_weights_requires_2d_one_hot_targets():
    y_true_1d = np.array([0, 1, 0, 1], dtype=np.int64)

    with pytest.raises(ValueError, match="Expected 2D one-hot encoded targets"):
        compute_class_weights(y_true_1d, method="balanced")
