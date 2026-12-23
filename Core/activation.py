"""Small collection of differentiable activation functions."""

import numpy as np

from Core.tensor import Tensor


def relu(x: Tensor) -> Tensor:
    """Keep positive values, turn the others into 0."""

    out = Tensor(np.maximum(0.0, x.data), copy=False, requires_grad=x.requires_grad, _children=(x,), _op="relu")

    def _backward() -> None:
        x._accumulate_grad(out.grad * (x.data > 0.0))

    out._backward = _backward
    return out


def sigmoid(x: Tensor) -> Tensor:
    """Squash values between 0 and 1."""

    # Two formulas, so that neither large positive nor large negative inputs overflow.
    sig = np.empty_like(x.data, dtype=np.float64)
    positive = x.data >= 0
    sig[positive] = 1.0 / (1.0 + np.exp(-x.data[positive]))
    exp_x = np.exp(x.data[~positive])
    sig[~positive] = exp_x / (1.0 + exp_x)

    out = Tensor(sig, copy=False, requires_grad=x.requires_grad, _children=(x,), _op="sigmoid")
    out._logits = x  # lets binary_cross_entropy stay exact when sig is 0 or 1

    def _backward() -> None:
        x._accumulate_grad(out.grad * sig * (1.0 - sig))

    out._backward = _backward
    return out


def tanh(x: Tensor) -> Tensor:
    """Squash values between -1 and 1."""

    tanh_value = np.tanh(x.data)
    out = Tensor(tanh_value, copy=False, requires_grad=x.requires_grad, _children=(x,), _op="tanh")

    def _backward() -> None:
        x._accumulate_grad(out.grad * (1.0 - tanh_value * tanh_value))

    out._backward = _backward
    return out


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Turn values into probabilities that add up to 1 along ``axis``."""

    shifted = x.data - np.max(x.data, axis=axis, keepdims=True)
    exp_shifted = np.exp(shifted)
    probs = exp_shifted / np.sum(exp_shifted, axis=axis, keepdims=True)

    out = Tensor(probs, copy=False, requires_grad=x.requires_grad, _children=(x,), _op="softmax")
    if axis in (-1, x.ndim - 1):
        out._logits = x  # lets categorical_cross_entropy stay exact when a probability is 0

    def _backward() -> None:
        # Jacobian-vector product for softmax without building full Jacobian.
        dot = np.sum(out.grad * probs, axis=axis, keepdims=True)
        x._accumulate_grad(probs * (out.grad - dot))

    out._backward = _backward
    return out


def log_softmax(x: Tensor) -> Tensor:
    """Return ``log(softmax(x))`` along the last axis, exact even for tiny probabilities."""

    shifted = x.data - np.max(x.data, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))

    out = Tensor(log_probs, copy=False, requires_grad=x.requires_grad, _children=(x,), _op="log_softmax")

    def _backward() -> None:
        x._accumulate_grad(out.grad - np.exp(log_probs) * np.sum(out.grad, axis=-1, keepdims=True))

    out._backward = _backward
    return out


def log_sigmoid(x: Tensor) -> Tensor:
    """Return ``log(sigmoid(x))``, exact even for tiny probabilities."""

    log_sig = -np.logaddexp(0.0, -x.data)
    out = Tensor(log_sig, copy=False, requires_grad=x.requires_grad, _children=(x,), _op="log_sigmoid")

    def _backward() -> None:
        # The derivative is sigmoid(-x).
        x._accumulate_grad(out.grad * np.exp(-np.logaddexp(0.0, x.data)))

    out._backward = _backward
    return out
