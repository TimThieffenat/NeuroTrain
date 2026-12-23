"""Evaluation helpers separated from training logic."""

from typing import Any, Callable

import numpy as np

from Core.model import evaluation_mode
from Data.dataset import Dataset
from Evaluation.metrics import (
    accuracy,
    balanced_accuracy,
    classification_report,
    precision_recall_f1,
    regression_report,
    top_k_accuracy,
)

CLASSIFICATION_METRICS = {
    "accuracy",
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
    "top_k_accuracy",
}

REGRESSION_METRICS = {
    "mse",
    "rmse",
    "mae",
    "r2",
}


class Tester:
    """Evaluate a trained model on a held-out dataset."""

    __test__ = False

    def __init__(self, model: Any, loss_fn: Callable | None = None):
        self.model = model
        self.loss_fn = loss_fn

    def test_loss(self, dataset: Dataset, batch_size: int = 32) -> float:
        """Compute the average loss on a dataset."""

        if self.loss_fn is None:
            raise ValueError("Tester.test_loss requires a loss_fn")

        return average_loss(self.model, dataset, self.loss_fn, batch_size=batch_size)

    def predict(self, dataset: Dataset, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
        """Return stacked true labels and predictions."""

        return predict_dataset(self.model, dataset, batch_size=batch_size)

    def test_classification(
        self,
        dataset: Dataset,
        batch_size: int = 32,
        threshold: float = 0.5,
        average: str = "binary",
    ) -> dict[str, float]:
        """Return classification metrics for the dataset."""

        return evaluate_classification(
            self.model,
            dataset,
            batch_size=batch_size,
            threshold=threshold,
            average=average,
        )

    def test_regression(self, dataset: Dataset, batch_size: int = 32) -> dict[str, float]:
        """Return regression metrics for the dataset."""

        return evaluate_regression(self.model, dataset, batch_size=batch_size)

    def test(
        self,
        dataset: Dataset,
        metrics: str | list[str],
        batch_size: int = 32,
        threshold: float = 0.5,
        average: str = "binary",
    ) -> dict[str, float]:
        """Evaluate one or more metrics on the test dataset."""

        return eval(
            self.model,
            dataset,
            metrics=metrics,
            batch_size=batch_size,
            threshold=threshold,
            average=average,
        )


def predict_dataset(model: Any, dataset: Dataset, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Return stacked true labels and predictions for a dataset."""

    y_true_batches: list[np.ndarray] = []
    y_pred_batches: list[np.ndarray] = []

    with evaluation_mode(model):
        for x_batch, y_batch in dataset.batches(batch_size=batch_size, shuffle=False):
            y_pred = model(x_batch)
            y_true_batches.append(y_batch.numpy())
            y_pred_batches.append(y_pred.numpy())

    if not y_true_batches:
        return np.array([]), np.array([])

    y_true = np.concatenate(y_true_batches, axis=0)
    y_pred = np.concatenate(y_pred_batches, axis=0)
    return y_true, y_pred


def average_loss(model: Any, dataset: Dataset, loss_fn: Callable, batch_size: int = 32) -> float:
    """Average of ``loss_fn(y_true, y_pred)`` over all the samples of a dataset."""

    losses: list[float] = []
    batch_sizes: list[int] = []
    with evaluation_mode(model):
        for x_batch, y_batch in dataset.batches(batch_size=batch_size, shuffle=False):
            losses.append(float(loss_fn(y_batch, model(x_batch)).numpy()))
            batch_sizes.append(len(x_batch))

    if not losses:
        return float("nan")
    return float(np.average(losses, weights=batch_sizes))


def evaluate_classification(
    model: Any,
    dataset: Dataset,
    batch_size: int = 32,
    threshold: float = 0.5,
    average: str = "binary",
) -> dict[str, float]:
    """Evaluate classification metrics on a dataset."""

    y_true, y_pred = predict_dataset(model, dataset, batch_size=batch_size)
    if y_true.size == 0:
        return dict.fromkeys(("accuracy", "precision", "recall", "f1", "balanced_accuracy"), float("nan"))

    return classification_report(y_true, y_pred, threshold=threshold, average=average)


def evaluate_regression(model: Any, dataset: Dataset, batch_size: int = 32) -> dict[str, float]:
    """Evaluate regression metrics on a dataset."""

    y_true, y_pred = predict_dataset(model, dataset, batch_size=batch_size)
    if y_true.size == 0:
        return dict.fromkeys(("mse", "rmse", "mae", "r2"), float("nan"))

    return regression_report(y_true, y_pred)


def eval(
    model: Any,
    dataset: Dataset,
    metrics: str | list[str],
    batch_size: int = 32,
    threshold: float = 0.5,
    average: str = "binary",
) -> dict[str, float]:
    """High-level evaluation helper.

    Supported metric names:

    - Classification: accuracy, precision, recall, f1, balanced_accuracy, top_k_accuracy (k=3)
    - Regression: mse, rmse, mae, r2
    """

    if isinstance(metrics, str):
        metrics = [metrics]

    y_true, y_pred = predict_dataset(model, dataset, batch_size=batch_size)

    if y_true.size == 0:
        return {metric: float("nan") for metric in metrics}

    requested = set(metrics)
    unknown = requested - CLASSIFICATION_METRICS - REGRESSION_METRICS
    if unknown:
        supported = ", ".join(sorted(CLASSIFICATION_METRICS | REGRESSION_METRICS))
        raise ValueError(f"Unknown metric(s): {sorted(unknown)}. Supported metrics: {supported}")

    if requested <= REGRESSION_METRICS:
        report = regression_report(y_true, y_pred)
        return {metric: report[metric] for metric in metrics}

    if requested <= CLASSIFICATION_METRICS:
        # Only what was asked: some metrics do not exist for some datasets.
        values: dict[str, float] = {}
        if requested & {"precision", "recall", "f1"}:
            scores = precision_recall_f1(y_true, y_pred, threshold=threshold, average=average)
            values.update(zip(("precision", "recall", "f1"), scores))
        if "accuracy" in requested:
            values["accuracy"] = accuracy(y_true, y_pred, threshold=threshold)
        if "balanced_accuracy" in requested:
            values["balanced_accuracy"] = balanced_accuracy(y_true, y_pred, threshold=threshold)
        if "top_k_accuracy" in requested:
            several = y_pred.ndim == 2 and y_pred.shape[1] > 1
            values["top_k_accuracy"] = top_k_accuracy(y_true, y_pred, k=3) if several else float("nan")
        return {metric: values[metric] for metric in metrics}

    raise ValueError(
        "Cannot mix classification and regression metrics in the same eval() call. "
        "Use either all classification metrics or all regression metrics."
    )


evaluate = eval  # the same function, without hiding the eval of Python
