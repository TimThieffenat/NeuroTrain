"""Tests for dropout regularization layer."""

import numpy as np
import pytest

from Core.dropout import Dropout
from Core.tensor import Tensor


def test_dropout_preserves_input_shape():
    dropout = Dropout(p=0.5)
    x = Tensor(np.random.randn(32, 128).astype(np.float32))

    y = dropout(x)

    assert y.shape == x.shape


def test_dropout_training_mode_zeros_expected_fraction():
    dropout = Dropout(p=0.5).train()
    x = Tensor(np.ones((1000, 1000), dtype=np.float32))

    y = dropout(x)
    zero_fraction = np.mean(y.data == 0)

    assert 0.45 < zero_fraction < 0.55


def test_dropout_eval_mode_is_identity():
    dropout = Dropout(p=0.5).eval()
    x = Tensor(np.random.randn(64, 16).astype(np.float32))

    y = dropout(x)

    np.testing.assert_allclose(y.data, x.data)


def test_dropout_p_zero_is_identity_even_in_training():
    dropout = Dropout(p=0.0).train()
    x = Tensor(np.ones((100, 100), dtype=np.float32))

    y = dropout(x)

    np.testing.assert_allclose(y.data, x.data)


@pytest.mark.parametrize("invalid_p", [-0.1, 1.0, 1.5])
def test_dropout_rejects_invalid_probabilities(invalid_p: float):
    with pytest.raises(ValueError, match="Dropout probability"):
        Dropout(p=invalid_p)


def test_dropout_applies_inverted_scaling_on_kept_values():
    dropout = Dropout(p=0.5).train()
    x = Tensor(np.ones((6000, 200), dtype=np.float32))

    y = dropout(x)
    non_zero_values = y.data[y.data != 0]

    assert non_zero_values.size > 0
    np.testing.assert_allclose(np.mean(non_zero_values), 2.0, rtol=0.05)


def test_dropout_backward_uses_same_mask_and_scale():
    dropout = Dropout(p=0.5).train()
    x = Tensor(np.ones((800, 800), dtype=np.float32), requires_grad=True)

    y = dropout(x)
    y.sum().backward()

    assert x.grad is not None
    unique_grad_values = np.unique(np.round(x.grad, decimals=6))
    assert set(unique_grad_values).issubset({0.0, 2.0})
