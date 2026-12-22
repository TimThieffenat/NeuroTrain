"""Regression tests for the autograd engine, layers and losses."""

import numpy as np
import pytest

from Core.activation import relu, sigmoid, softmax
from Core.dropout import Dropout
from Core.layer import Linear, Sequential
from Core.loss import (
    binary_cross_entropy,
    categorical_cross_entropy,
    compute_class_weights,
    huber_loss,
    mse_loss,
)
from Core.model import NeuralNetwork
from Core.normalization import BatchNorm, InstanceNorm
from Core.optimizer import clip_grad_norm
from Core.tensor import Tensor, no_grad
from Data.dataset import Dataset
from Evaluation.eval import Tester, eval


def numerical_gradient(function, x: np.ndarray, step: float = 1e-5) -> np.ndarray:
    gradient = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        up, down = x.copy(), x.copy()
        up[index] += step
        down[index] -= step
        gradient[index] = (function(up) - function(down)) / (2 * step)
    return gradient


def test_backward_handles_very_long_graphs():
    x = Tensor(1.0, requires_grad=True)
    y = x
    for _ in range(5000):
        y = y + 1.0
    y.backward()
    assert np.isclose(x.grad, 1.0)


def test_second_backward_gives_the_same_gradient():
    x = Tensor(2.0, requires_grad=True)
    z = x * x * 3.0
    z.backward()
    x.zero_grad()
    z.backward()
    assert np.isclose(x.grad, 12.0)


def test_no_grad_builds_no_graph_and_ends_with_the_block():
    layer = Linear(3, 2)
    with no_grad():
        out = relu(layer(Tensor(np.ones((1, 3)))))
    assert not out.requires_grad
    assert not out._prev
    assert layer(Tensor(np.ones((1, 3)))).requires_grad


def test_no_grad_is_restored_after_an_error():
    with pytest.raises(RuntimeError):
        with no_grad():
            raise RuntimeError
    assert (Tensor(1.0, requires_grad=True) * 2.0).requires_grad


def test_dropout_called_twice_keeps_both_masks():
    x = Tensor(np.ones((1, 50)), requires_grad=True)
    dropout = Dropout(0.5)
    first, second = dropout(x), dropout(x)
    (first + second).sum().backward()
    # With an input of ones, the output is also the gradient.
    assert np.allclose(x.grad, first.data + second.data)


def test_dropout_gradient_adds_to_another_branch():
    x = Tensor(np.ones((2, 3)), requires_grad=True)
    hidden = x * 1.0
    dropped = Dropout(0.5)(hidden)
    (hidden.sum() + dropped.sum()).backward()
    assert np.allclose(x.grad, 1.0 + dropped.data)


def test_dropout_inside_sequential_follows_the_model_mode():
    model = NeuralNetwork([Sequential([Dropout(0.5)])])
    x = np.ones((4, 20))
    assert np.array_equal(model.predict(Tensor(x)).numpy(), x)


def test_batchnorm_uses_learned_statistics_for_inference():
    x = np.random.randn(500, 2) * 3 + 5
    norm = BatchNorm(2)
    model = NeuralNetwork([norm])
    for _ in range(100):
        model(Tensor(x))
    mean = norm.running_mean.copy()

    single = model.predict(Tensor(x[:1])).numpy()

    assert np.allclose(single, (x[:1] - x.mean(0)) / x.std(0), atol=1e-2)
    assert np.array_equal(norm.running_mean, mean)


def test_batchnorm_gradient_in_inference_mode():
    norm = BatchNorm(2)
    norm(Tensor(np.random.randn(20, 2) * 3))
    norm.set_training_mode(False)
    x0 = np.random.randn(4, 2)
    x = Tensor(x0, requires_grad=True)
    (norm(x) * norm(x)).sum().backward()
    expected = numerical_gradient(lambda v: float((norm(Tensor(v)).data ** 2).sum()), x0)
    assert np.allclose(x.grad, expected, atol=1e-6)


def test_instancenorm_backward_on_several_channels():
    norm = InstanceNorm(2)
    x0 = np.random.randn(3, 2, 4)
    weights = np.random.randn(3, 2, 4)
    x = Tensor(x0, requires_grad=True)
    out = norm(x)
    (out * Tensor(weights)).sum().backward()
    assert np.allclose(norm.gamma.grad, (weights * out.data).sum(axis=(0, 2)))
    assert np.allclose(norm.beta.grad, weights.sum(axis=(0, 2)))


@pytest.mark.parametrize("loss", [mse_loss, huber_loss, binary_cross_entropy, categorical_cross_entropy])
def test_losses_refuse_different_shapes(loss):
    with pytest.raises(ValueError, match="shape"):
        loss(Tensor([1.0, 0.0, 1.0]), Tensor([[0.5], [0.5], [0.5]]))


def test_softmax_cross_entropy_still_learns_from_a_confident_mistake():
    logits = Tensor([[0.0, 30.0]], requires_grad=True)
    loss = categorical_cross_entropy(Tensor([[1.0, 0.0]]), softmax(logits))
    loss.backward()
    assert np.isclose(loss.data, 30.0)
    assert np.allclose(logits.grad, [[-1.0, 1.0]])


def test_sigmoid_cross_entropy_still_learns_from_a_confident_mistake():
    logits = Tensor([[800.0], [-800.0]], requires_grad=True)
    loss = binary_cross_entropy(Tensor([[0.0], [1.0]]), sigmoid(logits))
    loss.backward()
    assert np.isclose(loss.data, 800.0)
    assert np.allclose(logits.grad, [[0.5], [-0.5]])


def test_cross_entropy_gradients_match_numerical_ones():
    z0 = np.random.randn(5, 3)
    one_hot = Tensor(np.eye(3)[[0, 2, 1, 1, 0]])
    weights = np.array([0.5, 1.0, 2.0])
    cases = [
        lambda z: categorical_cross_entropy(one_hot, softmax(z), class_weights=weights),
        lambda z: binary_cross_entropy(one_hot, sigmoid(z)),
    ]
    for case in cases:
        z = Tensor(z0, requires_grad=True)
        case(z).backward()
        assert np.allclose(z.grad, numerical_gradient(lambda v: float(case(Tensor(v)).data), z0), atol=1e-6)


def test_cross_entropy_accepts_plain_probabilities():
    loss = categorical_cross_entropy(Tensor([[1.0, 0.0]]), Tensor([[0.5, 0.5]]))
    assert np.isclose(loss.data, np.log(2.0))


def test_huber_loss_is_quadratic_then_linear():
    predicted = Tensor([0.5, 3.0, -3.0], requires_grad=True)
    loss = huber_loss(Tensor([0.0, 0.0, 0.0]), predicted)
    loss.backward()
    assert np.isclose(loss.data, (0.125 + 2.5 + 2.5) / 3)
    assert np.allclose(predicted.grad, np.array([0.5, 1.0, -1.0]) / 3)


def test_class_weights_ignore_an_absent_class():
    weights = compute_class_weights(np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0]]))
    assert weights[2] == 0.0


def test_clip_grad_norm_limits_the_total_norm():
    a, b = Tensor([0.0], requires_grad=True), Tensor([0.0], requires_grad=True)
    a.grad, b.grad = np.array([3.0]), np.array([4.0])
    assert np.isclose(clip_grad_norm([a, b], 1.0), 5.0)
    assert np.allclose([a.grad[0], b.grad[0]], [0.6, 0.8])


def test_clip_grad_norm_keeps_small_gradients():
    a = Tensor([0.0], requires_grad=True)
    a.grad = np.array([0.5])
    clip_grad_norm([a], 1.0)
    assert a.grad[0] == 0.5


def test_evaluation_disables_dropout_then_restores_training():
    dropout = Dropout(0.5)
    model = NeuralNetwork([Linear(2, 64), dropout, Linear(64, 1)])
    x = np.random.randn(50, 2)
    dataset = Dataset(Tensor(x), Tensor(x[:, :1]))
    assert eval(model, dataset, "mse") == eval(model, dataset, "mse")
    assert Tester(model, mse_loss).test_loss(dataset) == Tester(model, mse_loss).test_loss(dataset)
    assert dropout.training
