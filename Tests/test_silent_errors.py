"""Cases that used to give a wrong result without any error."""

import numpy as np
import pytest

from Core.layer import Linear
from Core.loss import categorical_cross_entropy, mse_loss
from Core.model import NeuralNetwork, class_indices
from Core.tensor import Tensor
from Data.dataset import Dataset, load_csv
from Evaluation.eval import Tester
from Evaluation.metrics import accuracy, mse, r2_score
from Export.model_io import save_predictions
from Neighbors.knn import squared_distances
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


def test_distances_far_from_zero() -> None:
    points = np.array([[0.0, 0.0], [3.0, 4.0]])
    np.testing.assert_array_equal(squared_distances(points + 1e8, points + 1e8), [[0, 25], [25, 0]])


@pytest.mark.parametrize("classes", [[-1, 1], [0.5, 1.0]])
def test_classes_that_are_not_whole_numbers_from_zero_are_refused(classes) -> None:
    with pytest.raises(ValueError, match="whole numbers"):
        class_indices(np.array(classes))


def test_csv_with_one_column_or_one_row(tmp_path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("1\n2\n3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="2 columns"):
        load_csv(path)
    path.write_text("a#1,5\n", encoding="utf-8")
    save_predictions(path, np.array([[0.0, 1.0]]), tmp_path / "out.csv")
    assert (tmp_path / "out.csv").read_text(encoding="utf-8").splitlines() == ["id,class", "a#1,class_1"]


def test_class_weights_given_as_a_list_count() -> None:
    data = Dataset(Tensor([[0.8, 0.2], [0.7, 0.3]]), Tensor(np.eye(2)))
    losses = [
        NeuralNetworkTrainer(NeuralNetwork([]), categorical_cross_entropy, class_weights=weights).evaluate(data)
        for weights in ([1.0, 9.0], np.array([1.0, 9.0]), None)
    ]
    assert losses[0] == losses[1] != losses[2]


def test_type_error_inside_a_loss_is_not_hidden() -> None:
    def broken(y_true, y_pred, class_weights=None):
        raise TypeError("broken")

    trainer = NeuralNetworkTrainer(NeuralNetwork([]), broken, class_weights=np.ones(2))
    with pytest.raises(TypeError, match="broken"):
        trainer.evaluate(Dataset(Tensor([[1.0]]), Tensor([[1.0]])))
