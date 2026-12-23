"""Dropout regularization layer."""

import numpy as np

from Core.layer import Layer
from Core.tensor import Tensor


class Dropout(Layer):
    """Dropout regularization layer.

    During training, randomly sets activations to zero with probability ``p`` and
    scales the others by ``1 / (1 - p)`` (inverted dropout), so that their average
    does not change. During inference, does nothing.

    This prevents co-adaptation of neurons and reduces overfitting.

    Parameters
    ----------
    p : float, default=0.5
        Probability of dropping a neuron, in [0, 1).
    """

    def __init__(self, p: float = 0.5):
        if not 0 <= p < 1:
            raise ValueError(f"Dropout probability must be in [0, 1), got {p}")

        self.p = p
        self.training = True
        self.mask = None  # Mask of the latest call

    def set_training_mode(self, training: bool) -> None:
        """Drop neurons (training) or let everything through (inference)."""

        self.training = training

    def train(self) -> "Dropout":
        """Set to training mode (dropout active)."""

        self.set_training_mode(True)
        return self

    def eval(self) -> "Dropout":
        """Set to evaluation mode (dropout inactive)."""

        self.set_training_mode(False)
        return self

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0:
            return x

        keep_prob = 1.0 - self.p
        scale = 1.0 / keep_prob
        mask = np.random.binomial(1, keep_prob, size=x.shape)
        self.mask = mask

        out = Tensor(x.data * mask * scale, copy=False, requires_grad=x.requires_grad, _children=(x,), _op="dropout")

        def _backward() -> None:
            x._accumulate_grad(out.grad * mask * scale)

        out._backward = _backward
        return out
