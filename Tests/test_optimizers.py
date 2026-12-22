import json

import numpy as np
import pytest

from Core.optimizer import SGD, AdaGrad, Adam, Lion, RMSProp, cosine_decay
from Core.tensor import Tensor


def test_sgd_step_updates_parameter():
    param = Tensor(np.array([1.0, -2.0]), requires_grad=True)
    param.grad = np.array([0.5, -0.5])

    optimizer = SGD([param], lr=0.1)
    optimizer.step()

    assert np.allclose(param.data, np.array([0.95, -1.95]))


def test_optimizer_zero_grad_clears_gradients():
    param = Tensor(np.array([1.0]), requires_grad=True)
    param.grad = np.array([1.23])

    optimizer = SGD([param], lr=0.1)
    optimizer.zero_grad()

    assert param.grad is None


def test_adam_step_updates_parameter():
    param = Tensor(np.array([1.0, 2.0]), requires_grad=True)
    optimizer = Adam([param], lr=0.01)

    param.grad = np.array([0.1, -0.2])
    before = param.data.copy()
    optimizer.step()

    assert np.any(before != param.data)


def two_steps(optimizer_class, **options) -> np.ndarray:
    """Position after two steps with the gradients 2, then 1, starting from 0."""
    parameter = Tensor([0.0], requires_grad=True)
    optimizer = optimizer_class([parameter], **options)
    for gradient in (2.0, 1.0):
        parameter.grad = np.array([gradient])
        optimizer.step()
    return parameter.data


def test_adagrad_steps_shrink_with_all_past_gradients():
    assert np.allclose(two_steps(AdaGrad, lr=0.1), -0.1 * (2 / 2 + 1 / np.sqrt(5)))


def test_rmsprop_steps_follow_recent_gradients():
    # Averages of the squares: 0.1 * 4 = 0.4, then 0.9 * 0.4 + 0.1 * 1 = 0.46.
    expected = -0.1 * (2 / np.sqrt(0.4) + 1 / np.sqrt(0.46))
    assert np.allclose(two_steps(RMSProp, lr=0.1, decay=0.9), expected)


def test_nesterov_looks_one_step_ahead():
    # Speeds: 2, then 0.5 * 2 + 1 = 2. Each step adds half of the speed to the gradient.
    expected = -0.1 * ((2 + 0.5 * 2) + (1 + 0.5 * 2))
    assert np.allclose(two_steps(SGD, lr=0.1, momentum=0.5, nesterov=True), expected)


def test_nesterov_needs_momentum():
    with pytest.raises(ValueError, match="momentum"):
        SGD([], nesterov=True)


def test_lion_steps_all_have_the_same_length():
    assert np.allclose(two_steps(Lion, lr=0.1), -0.2)


def test_lion_follows_its_memory_against_one_opposite_gradient():
    parameter = Tensor([0.0], requires_grad=True)
    optimizer = Lion([parameter], lr=0.1, beta1=0.9, beta2=0.5)
    for gradient in (2.0, -1.0):
        parameter.grad = np.array([gradient])
        optimizer.step()
    # Memory 1 after the first step: 0.9 * 1 - 0.1 * 1 is still positive.
    assert np.allclose(parameter.data, -0.2)


def test_cosine_decay_goes_smoothly_from_start_to_end():
    rates = [cosine_decay(step, 10, start=1.0, end=0.1) for step in range(13)]
    assert rates[0] == 1.0
    assert np.isclose(rates[5], 0.55)
    assert np.allclose(rates[10:], 0.1)
    assert all(after < before for before, after in zip(rates[:10], rates[1:11]))


@pytest.mark.parametrize("optimizer_class", [AdaGrad, RMSProp, Lion])
def test_optimizer_resumes_from_its_saved_state(optimizer_class):
    parameter = Tensor([1.0, -2.0], requires_grad=True)
    optimizer = optimizer_class([parameter])
    parameter.grad = np.array([3.0, 0.5])
    optimizer.step()

    copy = Tensor(parameter.data, requires_grad=True)
    resumed = optimizer_class([copy])
    resumed.load_state_dict(json.loads(json.dumps(optimizer.state_dict())))
    copy.grad = parameter.grad
    optimizer.step()
    resumed.step()
    assert np.array_equal(copy.data, parameter.data)
