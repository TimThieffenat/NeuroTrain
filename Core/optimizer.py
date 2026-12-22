"""Optimizers for the neural network framework."""

import math
from abc import ABC
from typing import Iterable
import numpy as np

from Core.tensor import Tensor


def clip_grad_norm(parameters: Iterable[Tensor], max_norm: float) -> float:
    """Scale the gradients down if their total norm exceeds ``max_norm``.

    Call it between ``backward()`` and ``step()``. Returns the norm before scaling.
    """

    gradients = [parameter for parameter in parameters if parameter.grad is not None]
    norm = float(np.sqrt(sum(np.sum(parameter.grad ** 2) for parameter in gradients)))
    if norm > max_norm:
        for parameter in gradients:
            parameter.grad = parameter.grad * (max_norm / norm)
    return norm


def cosine_decay(step: int, total: int, start: float, end: float = 0.0) -> float:
    """Learning rate going smoothly from ``start`` to ``end`` in ``total`` steps.

    Big steps first to learn fast, small ones at the end to settle:
    ``optimizer.lr = cosine_decay(game, games, start=0.001, end=0.0001)``.
    """

    progress = min(step / total, 1.0) if total > 0 else 0.0
    share = (1.0 + math.cos(math.pi * progress)) / 2.0
    return share * start + (1.0 - share) * end


class Optimizer(ABC):
    """Base class for all optimizers.

    Parameters
    ----------
    parameters:
        Iterable of trainable tensors.
    """

    def __init__(self, parameters: Iterable[Tensor]):
        self.parameters = list(parameters)

    def zero_grad(self) -> None:
        """Clear gradients stored on every parameter."""

        for parameter in self.parameters:
            if hasattr(parameter, "zero_grad"):
                parameter.zero_grad()
            else:
                parameter.grad = None

    def step(self) -> None:
        """Update parameters in place."""

        raise NotImplementedError

    def state_dict(self) -> dict:
        """Everything needed to resume training, ready for JSON."""

        state = {}
        for name, value in vars(self).items():
            if name == "parameters":
                continue
            if isinstance(value, dict):  # one array per parameter, stored by position
                arrays = [value.get(id(parameter)) for parameter in self.parameters]
                value = [None if array is None else array.tolist() for array in arrays]
            state[name] = value
        return state

    def load_state_dict(self, state: dict) -> None:
        """Restore a state returned by ``state_dict``."""

        if state.keys() != vars(self).keys() - {"parameters"}:
            raise ValueError("The state comes from another kind of optimizer")
        for name, value in state.items():
            if isinstance(value, list):
                value = {
                    id(parameter): np.asarray(array, dtype=parameter.dtype)
                    for parameter, array in zip(self.parameters, value)
                    if array is not None
                }
            setattr(self, name, value)

    @staticmethod
    def _get_grad(parameter: Tensor) -> np.ndarray | None:
        grad = getattr(parameter, "grad", None)
        if grad is None:
            return None
        if isinstance(grad, Tensor):
            return grad.numpy()
        return np.asarray(grad)


class SGD(Optimizer):
    """Stochastic gradient descent.

    Parameters
    ----------
    parameters:
        Trainable tensors.
    lr:
        Learning rate.
    momentum:
        Optional momentum factor. Set to ``0.0`` to disable momentum.
    nesterov:
        Look one step ahead along the momentum, to brake before overshooting.
    """

    def __init__(
        self,
        parameters: Iterable[Tensor],
        lr: float = 0.01,
        momentum: float = 0.0,
        nesterov: bool = False,
    ):
        super().__init__(parameters)
        if nesterov and not momentum:
            raise ValueError("nesterov needs a momentum")
        self.lr = lr
        self.momentum = momentum
        self.nesterov = nesterov
        self._velocity: dict[int, np.ndarray] = {}

    def step(self) -> None:
        for parameter in self.parameters:
            grad = self._get_grad(parameter)
            if grad is None:
                continue

            if self.momentum:
                velocity = self._velocity.get(id(parameter))
                if velocity is None:
                    velocity = np.zeros_like(parameter.data)
                velocity = self.momentum * velocity + grad
                self._velocity[id(parameter)] = velocity
                update = grad + self.momentum * velocity if self.nesterov else velocity
            else:
                update = grad

            parameter.data = parameter.data - self.lr * update


class Adam(Optimizer):
    """Adam optimizer with the standard update rule.

    Parameters
    ----------
    parameters:
        Trainable tensors.
    lr:
        Learning rate.
    beta1:
        Exponential decay for the first moment.
    beta2:
        Exponential decay for the second moment.
    eps:
        Small constant for numerical stability.
    """

    def __init__(
        self,
        parameters: Iterable[Tensor],
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        super().__init__(parameters)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self._step_count = 0
        self._first_moment: dict[int, np.ndarray] = {}
        self._second_moment: dict[int, np.ndarray] = {}

    def step(self) -> None:
        self._step_count += 1

        for parameter in self.parameters:
            grad = self._get_grad(parameter)
            if grad is None:
                continue

            parameter_id = id(parameter)
            first_moment = self._first_moment.get(parameter_id, np.zeros_like(parameter.data))
            second_moment = self._second_moment.get(parameter_id, np.zeros_like(parameter.data))

            first_moment = self.beta1 * first_moment + (1.0 - self.beta1) * grad
            second_moment = self.beta2 * second_moment + (1.0 - self.beta2) * (grad * grad)

            first_moment_hat = first_moment / (1.0 - self.beta1 ** self._step_count)
            second_moment_hat = second_moment / (1.0 - self.beta2 ** self._step_count)

            parameter.data = parameter.data - self.lr * first_moment_hat / (np.sqrt(second_moment_hat) + self.eps)

            self._first_moment[parameter_id] = first_moment
            self._second_moment[parameter_id] = second_moment


class AdaGrad(Optimizer):
    """Each parameter slows down as its past gradients add up.

    Parameters
    ----------
    parameters:
        Trainable tensors.
    lr:
        Learning rate.
    eps:
        Small constant for numerical stability.
    """

    def __init__(self, parameters: Iterable[Tensor], lr: float = 0.01, eps: float = 1e-8):
        super().__init__(parameters)
        self.lr = lr
        self.eps = eps
        self._squares: dict[int, np.ndarray] = {}

    def step(self) -> None:
        for parameter in self.parameters:
            grad = self._get_grad(parameter)
            if grad is None:
                continue

            squares = self._squares.get(id(parameter), 0.0) + grad * grad
            self._squares[id(parameter)] = squares
            parameter.data = parameter.data - self.lr * grad / (np.sqrt(squares) + self.eps)


class RMSProp(Optimizer):
    """Like AdaGrad, but old gradients are forgotten, so learning never stalls.

    Parameters
    ----------
    parameters:
        Trainable tensors.
    lr:
        Learning rate.
    decay:
        Share of the past kept at every step.
    eps:
        Small constant for numerical stability.
    """

    def __init__(self, parameters: Iterable[Tensor], lr: float = 0.001, decay: float = 0.9, eps: float = 1e-8):
        super().__init__(parameters)
        self.lr = lr
        self.decay = decay
        self.eps = eps
        self._squares: dict[int, np.ndarray] = {}

    def step(self) -> None:
        for parameter in self.parameters:
            grad = self._get_grad(parameter)
            if grad is None:
                continue

            squares = self.decay * self._squares.get(id(parameter), 0.0) + (1.0 - self.decay) * grad * grad
            self._squares[id(parameter)] = squares
            parameter.data = parameter.data - self.lr * grad / (np.sqrt(squares) + self.eps)


class Lion(Optimizer):
    """Only follows the direction of the gradients: every step has the same length.

    Parameters
    ----------
    parameters:
        Trainable tensors.
    lr:
        Learning rate, usually 3 to 10 times smaller than for Adam.
    beta1:
        Share of the memory when choosing the direction.
    beta2:
        Share of the memory kept at every step.
    """

    def __init__(self, parameters: Iterable[Tensor], lr: float = 0.0001, beta1: float = 0.9, beta2: float = 0.99):
        super().__init__(parameters)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self._memory: dict[int, np.ndarray] = {}

    def step(self) -> None:
        for parameter in self.parameters:
            grad = self._get_grad(parameter)
            if grad is None:
                continue

            memory = self._memory.get(id(parameter), 0.0)
            direction = np.sign(self.beta1 * memory + (1.0 - self.beta1) * grad)
            self._memory[id(parameter)] = self.beta2 * memory + (1.0 - self.beta2) * grad
            parameter.data = parameter.data - self.lr * direction
