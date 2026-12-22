"""Training loop utilities with autograd support."""

import json
from typing import Callable
from pathlib import Path

import numpy as np

from Core.model import all_layers
from Core.normalization import BatchNorm
from Core.optimizer import cosine_decay
from Core.tensor import no_grad
from Data.dataset import Dataset
from Evaluation.metrics import accuracy, precision_recall_f1, balanced_accuracy
from Export.model_io import save_model
from Train.tracking import EarlyStopping, save_history

_CLASSIFICATION_METRICS = ("accuracy", "precision", "recall", "f1", "balanced_accuracy")


def _get_state(model) -> list[np.ndarray]:
    """Copy of the weights and of the statistics learned by BatchNorm."""

    arrays = [parameter.data for parameter in model.parameters()]
    for layer in all_layers(model):
        if isinstance(layer, BatchNorm):
            arrays += [layer.running_mean, layer.running_var]
    return [np.array(array, copy=True) for array in arrays]


def _set_state(model, state: list[np.ndarray]) -> None:
    current = _get_state(model)
    if [array.shape for array in current] != [array.shape for array in state]:
        raise ValueError("The saved weights do not match this model")

    remaining = iter(state)
    for parameter in model.parameters():
        parameter.data[...] = next(remaining)
    for layer in all_layers(model):
        if isinstance(layer, BatchNorm):
            layer.running_mean, layer.running_var = next(remaining).copy(), next(remaining).copy()


class NeuralNetworkTrainer:
    """Trainer for neural network models.

    Parameters
    ----------
    model:
        Callable object that takes inputs and returns predictions.
    loss_fn:
        Function ``loss_fn(y_true, y_pred)`` returning a scalar tensor.
        If loss_fn supports class_weights, they will be passed automatically.
    optimizer:
        Optimizer instance. Optional if you only want loss evaluation.
    class_weights : np.ndarray, optional
        Class weights for imbalanced datasets. Shape: (n_classes,)
        Passed to loss_fn if it accepts a class_weights parameter.
    """

    def __init__(self, model, loss_fn: Callable, optimizer=None, class_weights: np.ndarray | None = None):
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.class_weights = class_weights
        self.history: list[dict[str, float]] = []
        self.metrics_history: dict[str, list[float]] = {}
        self._loaded_history: list[dict[str, float]] = []

    def _call_loss_fn(self, y_true, y_pred):
        """Call loss function with class_weights if supported."""
        if self.class_weights is not None:
            try:
                return self.loss_fn(y_true, y_pred, class_weights=self.class_weights)
            except TypeError:
                # If loss_fn doesn't support class_weights, call without them
                return self.loss_fn(y_true, y_pred)
        return self.loss_fn(y_true, y_pred)

    def train(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset,
        epochs: int = 10,
        batch_size: int = 32,
        shuffle: bool = True,
        verbose: bool = True,
        early_stopping: bool = False,
        patience: int = 5,
        min_delta: float = 0.0,
        restore_best_weights: bool = True,
        save_metrics: list[str] | None = None,
        monitor: str = "val_loss",
        mode: str = "min",
        score_fn: Callable | None = None,
        history_path: str | Path | None = None,
        best_model_path: str | Path | None = None,
        final_lr: float | None = None,
    ) -> list[dict[str, float]]:
        """Run training and return per-epoch loss history.

        ``monitor`` is the metric that defines the best epoch, and ``mode`` says
        whether it should go down (``"min"``) or up (``"max"``). To follow
        something else than a loss, such as the score of a game, pass
        ``score_fn(model)`` and use ``monitor="score", mode="max"``.

        When ``early_stopping`` is enabled, training stops when that metric
        does not improve by at least ``min_delta`` for ``patience`` consecutive
        epochs. If ``restore_best_weights`` is True, the model goes back to its
        best epoch before returning. Training always stops on an invalid loss.

        ``final_lr`` lowers the learning rate smoothly, from its current value to
        this one at the last epoch.

        ``history_path`` and ``best_model_path`` are JSON files updated during
        training. After ``load_checkpoint``, epochs continue the loaded history.
        """

        stopper = EarlyStopping(patience=patience, min_delta=min_delta, mode=mode)
        tracked_metrics = list(save_metrics or ["train_loss", "val_loss"])
        if score_fn is not None and "score" not in tracked_metrics:
            tracked_metrics.append("score")
        if monitor not in tracked_metrics:
            tracked_metrics.append(monitor)
        supported = {f"{split}_{name}" for split in ("train", "val") for name in ("loss", *_CLASSIFICATION_METRICS)}
        if score_fn is not None:
            supported.add("score")
        unknown = [name for name in tracked_metrics if name not in supported]
        if unknown:
            raise ValueError(f"Unknown metric(s): {unknown}. Supported metrics: {sorted(supported)}")

        history: list[dict[str, float]] = self._loaded_history
        self._loaded_history = []
        self.metrics_history = {
            name: [row[name] for row in history if name in row] for name in tracked_metrics
        }
        # When resuming, an epoch must beat the best of the loaded history.
        for row in history:
            if monitor in row:
                stopper.update(row[monitor])
        best_state: list[np.ndarray] | None = None
        first_epoch = len(history) + 1
        first_lr = getattr(self.optimizer, "lr", None)
        if final_lr is not None and first_lr is None:
            raise ValueError("final_lr needs an optimizer with a learning rate")
        last_epoch = len(history) + epochs

        for epoch in range(first_epoch, last_epoch + 1):
            train_losses: list[float] = []
            batch_sizes: list[int] = []
            if final_lr is not None:
                self.optimizer.lr = cosine_decay(epoch - first_epoch, epochs - 1, first_lr, final_lr)
            self.model.train()  # Enable dropout during training

            for x_batch, y_batch in train_dataset.batches(batch_size=batch_size, shuffle=shuffle):
                y_pred = self.model(x_batch)
                loss = self._call_loss_fn(y_batch, y_pred)
                train_losses.append(float(loss.numpy()))
                batch_sizes.append(len(x_batch))
                if not np.isfinite(train_losses[-1]):
                    break

                if self.optimizer is not None:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

            train_loss = float(np.average(train_losses, weights=batch_sizes)) if train_losses else float("nan")
            self.model.eval()  # Disable dropout during validation
            val_loss = self.evaluate_loss(val_dataset, batch_size=batch_size)
            diverged = not np.isfinite(train_loss) and bool(train_losses)

            epoch_metrics: dict[str, float] = {"epoch": float(epoch)}
            if final_lr is not None:
                epoch_metrics["lr"] = self.optimizer.lr
            full_metrics = {
                "train_loss": train_loss,
                "val_loss": val_loss,
                **self._compute_requested_metrics(
                    train_dataset=train_dataset,
                    val_dataset=val_dataset,
                    batch_size=batch_size,
                    requested=tracked_metrics,
                ),
            }
            if score_fn is not None:
                with no_grad():
                    full_metrics["score"] = float(score_fn(self.model))

            for metric_name, metric_value in full_metrics.items():
                if metric_name in tracked_metrics:
                    epoch_metrics[metric_name] = metric_value
                    self.metrics_history[metric_name].append(metric_value)

            history.append(epoch_metrics)
            if history_path is not None:
                save_history(history, history_path)

            if verbose:
                metric_chunks: list[str] = []
                for metric_name in tracked_metrics:
                    if metric_name in epoch_metrics:
                        metric_chunks.append(f"{metric_name}: {epoch_metrics[metric_name]:.6f}")
                if not metric_chunks:
                    metric_chunks = [f"train_loss: {train_loss:.6f}", f"val_loss: {val_loss:.6f}"]
                print(f"Epoch {epoch}/{last_epoch} - " + " - ".join(metric_chunks))

            if diverged:
                print(f"Stopped at epoch {epoch}: the loss is no longer a number. Try a lower learning rate.")
                break

            if stopper.update(full_metrics[monitor]):
                best_state = _get_state(self.model)
                if best_model_path is not None:
                    save_model(self.model, best_model_path)

            if early_stopping and stopper.should_stop:
                if verbose:
                    print(
                        f"Early stopping at epoch {epoch} "
                        f"(best_{monitor}={stopper.best:.6f})"
                    )
                break

        if restore_best_weights and best_state is not None:
            _set_state(self.model, best_state)

        self.history = history
        return history

    def save_checkpoint(self, file_path: str | Path) -> Path:
        """Save the weights, the optimizer and the history, to resume training later.

        Use ``restore_best_weights=False`` in ``train`` to continue exactly
        where training stopped.
        """

        payload = {
            "state": [array.tolist() for array in _get_state(self.model)],
            "optimizer": None if self.optimizer is None else self.optimizer.state_dict(),
            "history": self.history,
        }
        output_path = Path(file_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload), encoding="utf-8")
        return output_path

    def load_checkpoint(self, file_path: str | Path) -> None:
        """Restore a checkpoint into a model and an optimizer built the same way."""

        payload = json.loads(Path(file_path).read_text(encoding="utf-8"))
        _set_state(self.model, [np.asarray(array, dtype=float) for array in payload["state"]])
        if self.optimizer is not None and payload["optimizer"] is not None:
            self.optimizer.load_state_dict(payload["optimizer"])
        self.history = payload["history"]
        self._loaded_history = list(self.history)

    def _predict_dataset(self, dataset: Dataset, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        y_true_batches: list[np.ndarray] = []
        y_pred_batches: list[np.ndarray] = []
        self.model.eval()  # Disable dropout during prediction

        with no_grad():
            for x_batch, y_batch in dataset.batches(batch_size=batch_size, shuffle=False):
                y_pred = self.model(x_batch)
                y_true_batches.append(y_batch.numpy())
                y_pred_batches.append(y_pred.numpy())

        if not y_true_batches:
            return np.array([]), np.array([])

        return np.vstack(y_true_batches), np.vstack(y_pred_batches)

    def _compute_split_metrics(self, dataset: Dataset, batch_size: int) -> dict[str, float]:
        y_true, y_pred = self._predict_dataset(dataset, batch_size=batch_size)
        if y_true.size == 0:
            return {
                "accuracy": float("nan"),
                "precision": float("nan"),
                "recall": float("nan"),
                "f1": float("nan"),
                "balanced_accuracy": float("nan"),
            }

        precision_score, recall_score, f1_score = precision_recall_f1(
            y_true,
            y_pred,
            average="macro",
        )

        return {
            "accuracy": accuracy(y_true, y_pred),
            "precision": precision_score,
            "recall": recall_score,
            "f1": f1_score,
            "balanced_accuracy": balanced_accuracy(y_true, y_pred),
        }

    def _compute_requested_metrics(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset,
        batch_size: int,
        requested: list[str],
    ) -> dict[str, float]:
        supported = _CLASSIFICATION_METRICS
        need_train = any(name.startswith("train_") and name[6:] in supported for name in requested)
        need_val = any(name.startswith("val_") and name[4:] in supported for name in requested)

        computed: dict[str, float] = {}

        if need_train:
            train_scores = self._compute_split_metrics(train_dataset, batch_size=batch_size)
            for metric_name, metric_value in train_scores.items():
                computed[f"train_{metric_name}"] = metric_value

        if need_val:
            val_scores = self._compute_split_metrics(val_dataset, batch_size=batch_size)
            for metric_name, metric_value in val_scores.items():
                computed[f"val_{metric_name}"] = metric_value

        return computed

    def plot_history(self, metric_name: str, title: str, save_path: str | Path) -> Path:
        """Save a training history plot to disk without displaying it."""

        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError("matplotlib is required for plot_history") from exc

        output_path = Path(save_path)
        if output_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".svg"}:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path = output_path.parent / f"{metric_name}_history.png"
        else:
            output_path.parent.mkdir(parents=True, exist_ok=True)

        if metric_name in {"loss", "accuracy", "precision", "recall", "f1", "balanced_accuracy"}:
            train_key = f"train_{metric_name}"
            val_key = f"val_{metric_name}"
            series = [
                (train_key, self.metrics_history.get(train_key, []), "Train"),
                (val_key, self.metrics_history.get(val_key, []), "Validation"),
            ]
        else:
            series = [(metric_name, self.metrics_history.get(metric_name, []), metric_name)]

        if not any(values for _, values, _ in series):
            raise ValueError(f"No history found for metric '{metric_name}'")

        plt.figure(figsize=(8, 5))
        for _, values, label in series:
            if values:
                epochs = np.arange(1, len(values) + 1)
                plt.plot(epochs, values, label=label)

        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(metric_name.capitalize())
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
        return output_path

    def evaluate_loss(self, dataset: Dataset, batch_size: int = 32) -> float:
        """Compute average loss on a dataset."""

        losses: list[float] = []
        batch_sizes: list[int] = []
        self.model.eval()  # Disable dropout during evaluation
        with no_grad():
            for x_batch, y_batch in dataset.batches(batch_size=batch_size, shuffle=False):
                y_pred = self.model(x_batch)
                loss = self._call_loss_fn(y_batch, y_pred)
                losses.append(float(loss.numpy()))
                batch_sizes.append(len(x_batch))

        if not losses:
            return float("nan")
        return float(np.average(losses, weights=batch_sizes))

    # Backward-compatible alias.
    def evaluate(self, dataset: Dataset, batch_size: int = 32) -> float:
        return self.evaluate_loss(dataset, batch_size=batch_size)


def train(
    model,
    train_dataset: Dataset,
    val_dataset: Dataset,
    loss_fn: Callable,
    optimizer=None,
    epochs: int = 10,
    batch_size: int = 32,
    shuffle: bool = True,
    verbose: bool = True,
    early_stopping: bool = False,
    patience: int = 5,
    min_delta: float = 0.0,
    restore_best_weights: bool = True,
    save_metrics: list[str] | None = None,
    class_weights: np.ndarray | None = None,
    **options,
) -> list[dict[str, float]]:
    """High-level training helper. ``options`` go to ``NeuralNetworkTrainer.train``."""

    trainer = NeuralNetworkTrainer(model=model, loss_fn=loss_fn, optimizer=optimizer, class_weights=class_weights)
    return trainer.train(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=shuffle,
        verbose=verbose,
        early_stopping=early_stopping,
        patience=patience,
        min_delta=min_delta,
        restore_best_weights=restore_best_weights,
        save_metrics=save_metrics,
        **options,
    )


# Backward-compatible alias during transition.
Trainer = NeuralNetworkTrainer
