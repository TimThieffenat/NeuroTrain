"""Tests for class-weight handling in NeuralNetworkTrainer."""

import numpy as np

from Core.activation import relu
from Core.layer import Linear
from Core.loss import categorical_cross_entropy, compute_class_weights
from Core.model import NeuralNetwork
from Core.optimizer import Adam
from Core.tensor import Tensor
from Data.dataset import Dataset
from Train.train import NeuralNetworkTrainer


def _build_classifier_model() -> NeuralNetwork:
    model = NeuralNetwork()
    model.add(Linear(5, 3))
    model.add(relu)
    model.add(Linear(3, 2))
    return model


def _build_train_val_datasets() -> tuple[Dataset, Dataset]:
    x_train = np.random.randn(11, 5).astype(np.float32)
    y_train = np.vstack([np.array([[1, 0]], dtype=np.float32) for _ in range(10)] + [np.array([[0, 1]], dtype=np.float32)])
    train_dataset = Dataset(x=Tensor(x_train), y=Tensor(y_train))

    x_val = np.random.randn(4, 5).astype(np.float32)
    y_val = np.eye(2, dtype=np.float32)[[0, 1, 0, 1]]
    val_dataset = Dataset(x=Tensor(x_val), y=Tensor(y_val))
    return train_dataset, val_dataset


def test_trainer_with_class_weights_runs_and_returns_finite_losses():
    model = _build_classifier_model()
    train_dataset, val_dataset = _build_train_val_datasets()
    class_weights = compute_class_weights(train_dataset.y, method="balanced")

    trainer = NeuralNetworkTrainer(
        model=model,
        loss_fn=categorical_cross_entropy,
        optimizer=Adam(model.parameters(), lr=0.01),
        class_weights=class_weights,
    )

    history = trainer.train(train_dataset, val_dataset, epochs=3, batch_size=4, verbose=False)

    assert len(history) == 3
    assert np.isfinite(history[-1]["train_loss"])
    assert np.isfinite(history[-1]["val_loss"])


def test_trainer_forwards_class_weights_when_loss_supports_it():
    captured_weights: list[np.ndarray | None] = []

    def weighted_mse(y_true: Tensor, y_pred: Tensor, class_weights=None):
        captured_weights.append(class_weights)
        return ((y_pred - y_true) * (y_pred - y_true)).mean()

    model = _build_classifier_model()
    train_dataset, val_dataset = _build_train_val_datasets()
    class_weights = np.array([1.0, 2.0], dtype=np.float32)

    trainer = NeuralNetworkTrainer(
        model=model,
        loss_fn=weighted_mse,
        optimizer=Adam(model.parameters(), lr=0.01),
        class_weights=class_weights,
    )

    trainer.evaluate_loss(val_dataset, batch_size=2)

    assert len(captured_weights) > 0
    assert any(weights is class_weights for weights in captured_weights)


def test_trainer_falls_back_when_loss_does_not_accept_class_weights():
    model = _build_classifier_model()
    train_dataset, val_dataset = _build_train_val_datasets()

    def plain_mse(y_true: Tensor, y_pred: Tensor):
        return ((y_pred - y_true) * (y_pred - y_true)).mean()

    trainer = NeuralNetworkTrainer(
        model=model,
        loss_fn=plain_mse,
        optimizer=Adam(model.parameters(), lr=0.01),
        class_weights=np.array([1.0, 3.0], dtype=np.float32),
    )

    loss = trainer.evaluate_loss(val_dataset, batch_size=2)

    assert np.isfinite(loss)
