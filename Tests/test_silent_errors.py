"""Cases that used to give a wrong result without any error."""

import numpy as np
import pytest

from Core.layer import Linear
from Core.loss import mse_loss
from Core.model import NeuralNetwork
from Core.tensor import Tensor
from Data.dataset import Dataset, load_csv
from Evaluation.eval import Tester
from Evaluation.metrics import accuracy, mse, r2_score
from Train.train import NeuralNetworkTrainer
from Tree import XGBoostClassifier


def test_transpose_gradient_with_negative_axes() -> None:
    x = Tensor(np.zeros((2, 3, 4)), requires_grad=True)
    weights = np.arange(24.0).reshape(4, 2, 3)
    (x.transpose(-1, 0, 1) * Tensor(weights)).sum().backward()
    np.testing.assert_allclose(x.grad, weights.transpose(1, 2, 0))


def test_xgboost_keeps_labels_when_a_class_is_missing() -> None:
    x = Tensor(np.arange(20.0).reshape(-1, 1))
    y = Tensor(np.repeat([0, 2], 10))
    model = XGBoostClassifier(n_rounds=5, random_state=0).fit(x, y)
    assert model.predict(x).shape == (20, 3)
    assert accuracy(y, model.predict(x)) == 1.0


def test_regression_metrics_accept_column_predictions() -> None:
    y = np.arange(4.0)
    assert mse(y, y.reshape(-1, 1)) == 0.0
    assert r2_score(y, y.reshape(-1, 1)) == 1.0


def test_metrics_refuse_different_lengths() -> None:
    with pytest.raises(ValueError, match="same"):
        accuracy([0, 1, 1], [[0.9]])
    with pytest.raises(ValueError, match="same"):
        mse([1.0, 2.0], [1.0])


def test_csv_missing_number_becomes_nan(tmp_path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("9,red,0\n10,,1\n,blue,1\n", encoding="utf-8")
    x = load_csv(path).x.numpy()
    np.testing.assert_array_equal(x[:, 0], [9.0, 10.0, np.nan])
    np.testing.assert_array_equal(x[:, 1], [2.0, 0.0, 1.0])  # text is still encoded


def test_csv_keeps_text_after_a_hash(tmp_path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("a#1,5\nb#2,6\n", encoding="utf-8")
    np.testing.assert_array_equal(load_csv(path).y.numpy()[:, 0], [5.0, 6.0])


def test_average_loss_counts_each_sample_once() -> None:
    data = Dataset(Tensor([[0.0], [0.0], [3.0]]), Tensor(np.zeros((3, 1))))
    layer = Linear(1, 1)
    layer.weight.data[:] = 1.0
    layer.bias.data[:] = 0.0
    trainer = NeuralNetworkTrainer(NeuralNetwork([layer]), mse_loss)
    assert trainer.evaluate(data, batch_size=2) == pytest.approx(3.0)
    assert Tester(trainer.model, mse_loss).test_loss(data, batch_size=2) == pytest.approx(3.0)
