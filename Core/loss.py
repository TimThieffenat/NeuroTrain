"""Loss functions for the neural network framework."""

import numpy as np

from Core.activation import log_sigmoid, log_softmax
from Core.tensor import Tensor


def _check_shapes(y_true: Tensor, y_pred: Tensor) -> None:
    """NumPy would silently compare every target with every prediction."""

    if np.shape(y_true) != np.shape(y_pred):
        raise ValueError(
            f"y_true and y_pred must have the same shape, got {np.shape(y_true)} and {np.shape(y_pred)}"
        )


def compute_class_weights(y_true: Tensor | np.ndarray, method: str = "balanced") -> np.ndarray:
    """Compute class weights for imbalanced datasets.

    Parameters
    ----------
    y_true : Tensor or np.ndarray
        One-hot encoded targets of shape (n_samples, n_classes)
    method : str, default="balanced"
        Method for computing weights:
        - "balanced": weight = n_samples / (n_classes * n_class_samples)
          Automatically accounts for class imbalance
        - "inverse_freq": weight = 1 / n_class_samples
          Simpler, inversely proportional to the size of the class
        A class without any sample gets a weight of 0.

    Returns
    -------
    np.ndarray
        Class weights of shape (n_classes,)

    Example
    -------
    >>> y = Tensor([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    >>> weights = compute_class_weights(y)
    >>> weights
    array([0.667, 1.333, 1.333])  # The frequent class 0 weighs less
    """

    y_data = np.asarray(y_true)
    if y_data.ndim != 2:
        raise ValueError(f"Expected 2D one-hot encoded targets, got shape {y_data.shape}")

    n_samples, n_classes = y_data.shape
    class_counts = np.sum(y_data, axis=0)

    if method == "balanced":
        # Every class gets the same total weight.
        weights = n_samples / (n_classes * np.maximum(class_counts, 1e-10))
    elif method == "inverse_freq":
        weights = 1.0 / np.maximum(class_counts, 1e-10)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'balanced' or 'inverse_freq'")

    return np.where(class_counts > 0, weights, 0.0).astype(np.float32)


def mse_loss(y_true: Tensor, y_pred: Tensor) -> Tensor:
    """Mean squared error.

    This is the classic regression loss.
    """

    _check_shapes(y_true, y_pred)
    diff = y_pred - y_true
    return (diff * diff).mean()


def huber_loss(y_true: Tensor, y_pred: Tensor, delta: float = 1.0) -> Tensor:
    """Quadratic for errors below ``delta``, linear above.

    One huge error cannot upset the whole network, which keeps
    reinforcement learning stable.
    """

    _check_shapes(y_true, y_pred)
    error = (y_pred - y_true).abs()
    quadratic = error.clip(max_value=delta)
    return (0.5 * quadratic * quadratic + delta * (error - quadratic)).mean()


def mae_loss(y_true: Tensor, y_pred: Tensor) -> Tensor:
    """Mean absolute error.

    This loss is less sensitive to large outliers than MSE.
    """

    _check_shapes(y_true, y_pred)
    return (y_pred - y_true).abs().mean()


def binary_cross_entropy(y_true: Tensor, y_pred: Tensor, eps: float = 1e-7) -> Tensor:
    """Binary cross-entropy for targets in ``{0, 1}``.

    ``y_pred`` is expected to contain probabilities between 0 and 1. The
    ``eps`` value avoids ``log(0)``. When they come straight from ``sigmoid``,
    its input is used instead: the loss is exact and ``eps`` is not needed.
    """

    _check_shapes(y_true, y_pred)
    logits = getattr(y_pred, "_logits", None)
    if logits is not None and y_pred._op == "sigmoid":
        log_true, log_false = log_sigmoid(logits), log_sigmoid(-logits)
    else:
        pred_tensor = y_pred.clip(eps, 1.0 - eps)
        log_true, log_false = pred_tensor.log(), (1.0 - pred_tensor).log()
    loss = -(y_true * log_true + (1.0 - y_true) * log_false)
    return loss.mean()


def categorical_cross_entropy(
    y_true: Tensor,
    y_pred: Tensor,
    eps: float = 1e-7,
    class_weights: np.ndarray | None = None,
) -> Tensor:
    """Categorical cross-entropy for one-hot targets.

    ``y_true`` should contain one-hot encoded labels and ``y_pred`` should
    contain class probabilities for each sample.

    Parameters
    ----------
    y_true : Tensor
        One-hot encoded targets
    y_pred : Tensor
        Predicted probabilities
    eps : float
        Small value to avoid log(0). Not needed when ``y_pred`` comes straight
        from ``softmax``: its input is used instead, and the loss is exact.
    class_weights : np.ndarray, optional
        Weights per class of shape (n_classes,). If provided, loss is weighted
        to account for class imbalance. Computed via compute_class_weights().
    """

    _check_shapes(y_true, y_pred)
    logits = getattr(y_pred, "_logits", None)
    if logits is not None and y_pred._op == "softmax":
        log_probs = log_softmax(logits)
    else:
        log_probs = y_pred.clip(eps, 1.0 - eps).log()
    per_sample = -(y_true * log_probs).sum(axis=-1)

    if class_weights is not None:
        # Each sample counts as much as its class.
        per_sample = per_sample * np.asarray(class_weights)[np.argmax(y_true.data, axis=-1)]

    return per_sample.mean()
