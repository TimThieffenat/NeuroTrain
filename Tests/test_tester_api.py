import numpy as np

from Core.activation import relu
from Core.layer import Linear
from Core.loss import mse_loss
from Core.model import NeuralNetwork
from Core.tensor import Tensor
from Data.dataset import Dataset, train_val_split
from Evaluation.eval import Tester
from Tree.xgboost import XGBoostClassifier


def build_model() -> NeuralNetwork:
    model = NeuralNetwork()
    model.add(Linear(2, 4))
    model.add(relu)
    model.add(Linear(4, 1))
    return model


def test_tester_can_compute_loss_and_metrics():
    np.random.seed(2)
    x_np = np.random.randn(30, 2)
    y_np = (2.0 * x_np[:, :1] - x_np[:, 1:2])

    x = Tensor(x_np)
    y = Tensor(y_np)
    ds = Dataset(x, y)
    _, test_ds = train_val_split(ds, val_ratio=0.2, shuffle=False)

    model = build_model()
    tester = Tester(model=model, loss_fn=mse_loss)

    loss = tester.test_loss(test_ds)
    metrics = tester.test(test_ds, metrics=["mse", "rmse", "mae", "r2"])

    assert np.isfinite(loss)
    assert set(metrics.keys()) == {"mse", "rmse", "mae", "r2"}
    assert all(np.isfinite(v) for v in metrics.values())


def test_tester_can_evaluate_xgboost_classification_metrics():
    rng = np.random.default_rng(9)
    x_np = rng.normal(size=(120, 3)).astype(np.float32)
    y_idx = (x_np[:, 0] - 0.5 * x_np[:, 1] > 0).astype(int)
    y_np = np.eye(2, dtype=np.float32)[y_idx]

    dataset = Dataset(Tensor(x_np), Tensor(y_np))
    train_ds, test_ds = train_val_split(dataset, val_ratio=0.25, shuffle=False)

    model = XGBoostClassifier(
        n_rounds=8,
        learning_rate=0.25,
        max_depth=2,
        subsample=0.9,
        split_strategy="unique",
        random_state=13,
    )
    model.fit(train_ds.x, train_ds.y)

    tester = Tester(model=model)
    metrics = tester.test_classification(
        test_ds,
        batch_size=32,
        average="binary",
    )

    assert set(metrics.keys()) == {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "specificity",
    }
    assert all(np.isfinite(value) for value in metrics.values())
