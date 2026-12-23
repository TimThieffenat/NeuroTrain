"""Model abstractions and neural-network implementation."""

from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Callable, Iterable, Iterator

import numpy as np

from Core.layer import Activation, Layer, Sequential
from Core.tensor import Tensor, no_grad


def all_layers(model: Any) -> Iterator[Layer]:
    """Every layer of a model, including those inside ``Sequential`` blocks."""

    for layer in getattr(model, "layers", []):
        yield layer
        yield from all_layers(layer)


@contextmanager
def evaluation_mode(model: Any) -> Iterator[None]:
    """Predict without dropout or gradients, then put every layer back in its mode."""

    modes = [(layer, layer.training) for layer in all_layers(model) if hasattr(layer, "training")]
    for layer, _ in modes:
        layer.training = False
    try:
        with no_grad():
            yield
    finally:
        for layer, training in modes:
            layer.training = training


def class_indices(y: np.ndarray) -> tuple[np.ndarray, int]:
    """Turn one-hot or integer targets into class indices and a number of classes."""

    if y.ndim == 2 and y.shape[1] > 1:
        return np.argmax(y, axis=1), y.shape[1]
    indices = y.reshape(-1).astype(int)
    if (indices != y.reshape(-1)).any() or indices.min() < 0:
        raise ValueError("classes must be whole numbers from 0, or one-hot")
    return indices, int(indices.max()) + 1


def one_hot(indices: np.ndarray, n_classes: int) -> np.ndarray:
    """Turn class indices into rows of 0 with a single 1."""

    return np.eye(n_classes, dtype=np.float32)[indices]


class Model(ABC):
    """Common contract for any trainable model in the framework."""

    def set_training_mode(self, training: bool) -> None:
        """Hook for model families that need train/eval behavior.

        Default implementation is a no-op (useful for tree-based estimators).
        """

        _ = training

    def train(self) -> "Model":
        """Set model to training mode when applicable."""

        self.set_training_mode(True)
        return self

    def eval(self) -> "Model":
        """Set model to evaluation mode when applicable."""

        self.set_training_mode(False)
        return self

    @abstractmethod
    def predict(self, x: Tensor) -> Tensor:
        """Run inference and return predictions."""


class Estimator(Model, ABC):
    """Base class for models trained with ``fit`` (trees, neighbors, clusters).

    This class defines a common non-neural API so every estimator can
    plug into evaluation and project scripts with a consistent interface.
    """

    def __init__(self):
        self._is_fitted = False

    @abstractmethod
    def fit(self, x: Tensor, y: Tensor | None = None) -> "Estimator":
        """Train the estimator using input features and targets, which unsupervised models ignore."""

    @abstractmethod
    def predict(self, x: Tensor) -> Tensor:
        """Return model predictions for each sample."""

    def __call__(self, x: Tensor) -> Tensor:
        """Make predictions when called as a function (for evaluation pipeline)."""

        return self.predict(x)

    def predict_proba(self, x: Tensor) -> Tensor:
        """Return class probabilities when available.

        Classifiers should override this method. The others can keep the
        default behavior and only implement ``predict``.
        """

        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement predict_proba"
        )

    @property
    def is_fitted(self) -> bool:
        """Whether the model has already been trained."""

        return self._is_fitted

    def _mark_fitted(self) -> None:
        """Mark estimator as trained (to be called by subclasses)."""

        self._is_fitted = True

    def _check_fitted(self) -> None:
        """To be called by subclasses before using what was learned."""

        if not self._is_fitted:
            raise ValueError("Model has not been fitted yet. Call fit() first.")


class NeuralNetwork(Sequential, Model):
    """Composable neural network container.

    This class allows building networks step by step:

    - ``model.add(layer)`` for regular layers
    - ``model.add(activation_function)`` for callables such as ``relu``
    """

    def __init__(self, layers: Iterable[Layer] | None = None):
        super().__init__(layers or [])

    def add(self, block: Layer | Callable[[Tensor], Tensor], name: str | None = None) -> "NeuralNetwork":
        """Append a layer or activation block to the model."""

        if isinstance(block, Layer):
            self.layers.append(block)
            return self

        if callable(block):
            activation_name = name or getattr(block, "__name__", "activation")
            self.layers.append(Activation(function=block, name=activation_name))
            return self

        raise TypeError("block must be a Layer instance or a callable activation")

    def predict(self, x: Tensor) -> Tensor:
        """Inference without dropout or gradients. The model keeps its training or evaluation mode."""

        with evaluation_mode(self):
            return self(x)
