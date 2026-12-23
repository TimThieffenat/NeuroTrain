"""Normalization layers with learnable parameters."""

import numpy as np

from Core.layer import Layer
from Core.tensor import Tensor


class _Normalization(Layer):
    """Shared by every normalization: center and reduce, then a learned scale (gamma) and shift (beta).

    They only differ by the values that share a mean and a variance.
    """

    def __init__(self, num_features: int, eps: float = 1e-5):
        self.num_features = num_features
        self.eps = eps
        self.gamma = Tensor.ones(num_features, requires_grad=True)
        self.beta = Tensor.zeros(num_features, requires_grad=True)

    def _normalize(
        self,
        x: Tensor,
        mean: np.ndarray,
        var: np.ndarray,
        axes: tuple[int, ...],
        features: int = -1,
    ) -> Tensor:
        """``features`` is the axis of the features.

        ``mean`` and ``var`` were computed over ``axes``, or are constants if it is empty.
        """

        features %= x.ndim
        shape = [1] * x.ndim
        shape[features] = self.num_features
        gamma = self.gamma.data.reshape(shape)
        deviation = np.sqrt(var + self.eps)
        normalized = (x.data - mean) / deviation

        out = Tensor(
            gamma * normalized + self.beta.data.reshape(shape),
            copy=False,
            requires_grad=x.requires_grad or self.gamma.requires_grad or self.beta.requires_grad,
            _children=(x, self.gamma, self.beta),
            _op=type(self).__name__.lower(),
        )

        def _backward() -> None:
            others = tuple(axis for axis in range(x.ndim) if axis != features)
            self.gamma._accumulate_grad((out.grad * normalized).sum(axis=others))
            self.beta._accumulate_grad(out.grad.sum(axis=others))

            grad = out.grad * gamma
            if axes:
                # Each value also moves the mean and the variance of its group.
                along = (grad * normalized).mean(axis=axes, keepdims=True)
                grad = grad - grad.mean(axis=axes, keepdims=True) - normalized * along
            x._accumulate_grad(grad / deviation)

        out._backward = _backward
        return out

    def parameters(self) -> list[Tensor]:
        return [self.gamma, self.beta]


class BatchNorm(_Normalization):
    """Batch normalization layer.

    Normalizes each feature across the batch, for inputs of shape ``(samples, num_features)``.
    Inference uses the running averages learned during training.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.9):
        super().__init__(num_features, eps)
        self.momentum = momentum
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)
        self.training = True

    def set_training_mode(self, training: bool) -> None:
        """Use the batch statistics (training) or the learned ones (inference)."""

        self.training = training

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.num_features:
            raise ValueError(f"Expected input of shape (samples, {self.num_features}), got {x.shape}")

        if not self.training:
            return self._normalize(x, self.running_mean, self.running_var, axes=())

        mean, var = x.data.mean(axis=0), x.data.var(axis=0)
        self.running_mean = self.momentum * self.running_mean + (1.0 - self.momentum) * mean
        self.running_var = self.momentum * self.running_var + (1.0 - self.momentum) * var
        return self._normalize(x, mean, var, axes=(0,))


class LayerNorm(_Normalization):
    """Layer normalization layer.

    Normalizes each sample across its features, for inputs of shape ``(..., num_features)``.
    """

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.num_features:
            raise ValueError(f"Expected input of shape (..., {self.num_features}), got {x.shape}")

        mean, var = x.data.mean(axis=-1, keepdims=True), x.data.var(axis=-1, keepdims=True)
        return self._normalize(x, mean, var, axes=(-1,))


class InstanceNorm(_Normalization):
    """Instance normalization layer, used primarily in style transfer and image tasks.

    Normalizes each channel of each sample, for inputs of shape ``(samples, num_features, ...)``.
    Without any dimension after the features, there is a single value per channel:
    each feature is then normalized across the batch, as in the training of BatchNorm.
    """

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim < 2 or x.shape[1] != self.num_features:
            raise ValueError(f"Expected input of shape (samples, {self.num_features}, ...), got {x.shape}")

        axes = tuple(range(2, x.ndim)) or (0,)
        mean, var = x.data.mean(axis=axes, keepdims=True), x.data.var(axis=axes, keepdims=True)
        return self._normalize(x, mean, var, axes=axes, features=1)
