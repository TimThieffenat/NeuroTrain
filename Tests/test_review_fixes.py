"""Results that used to be wrong without any error message."""

import warnings
from pathlib import Path

import numpy as np
import pytest

from Core.dropout import Dropout
from Core.layer import Linear
from Core.loss import mse_loss
from Core.model import NeuralNetwork
from Core.normalization import BatchNorm, InstanceNorm, LayerNorm
from Core.optimizer import SGD
from Core.tensor import Tensor
from Data.dataset import Dataset, load_csv, train_val_split
from Evaluation.eval import eval
from Evaluation.metrics import balanced_accuracy, precision_recall_f1
from Export.model_io import model_from_dict, model_to_dict, save_predictions
from Train.train import Trainer
from Tree import DecisionTreeClassifier, RandomForestClassifier, RegressionTreeRegressor, XGBoostClassifier


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_absent_class_does_not_lower_the_scores():
    labels = [0, 2, 0, 2]
    perfect = np.eye(3)[labels]
    assert balanced_accuracy(labels, perfect) == 1.0
    assert precision_recall_f1(labels, perfect, average="macro") == (1.0, 1.0, 1.0)


def test_binary_average_refuses_three_classes():
    dataset = Dataset(Tensor(np.eye(3)), Tensor(np.eye(3)))
    model = NeuralNetwork([Linear(3, 3)])
    with pytest.raises(ValueError, match="two classes"):
        eval(model, dataset, metrics="f1")
    assert np.isfinite(eval(model, dataset, metrics="accuracy")["accuracy"])


def test_astype_lets_gradients_through():
    x = Tensor([1.0, 2.0], requires_grad=True)
    (x.astype(np.float32) * 3.0).sum().backward()
    assert np.array_equal(x.grad, [3.0, 3.0])
    assert x.grad.dtype == x.dtype


def test_tensor_converts_to_numpy_without_warning():
    x = Tensor([1.0, 2.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        copy = np.array(x)
    copy[0] = 5.0
    assert x.data[0] == 1.0


def test_predicting_during_training_keeps_dropout_on():
    x = Tensor(np.ones((3, 2)))
    model = NeuralNetwork([Linear(2, 1), Dropout(0.5)])
    model.train()
    model.predict(x)
    Trainer(model, mse_loss).evaluate_loss(Dataset(x, Tensor(np.ones((3, 1)))))
    assert model.layers[1].training


def test_optimizer_refuses_a_state_with_another_number_of_parameters():
    parameters = [Tensor([1.0], requires_grad=True) for _ in range(2)]
    state = SGD(parameters, momentum=0.9).state_dict()
    with pytest.raises(ValueError):
        SGD(parameters[:1], momentum=0.9).load_state_dict(state)


@pytest.mark.parametrize(
    "layer, shape",
    [(BatchNorm(3), (5, 3)), (LayerNorm(3), (5, 3)), (LayerNorm(3), (2, 4, 3)), (InstanceNorm(3), (5, 3)),
     (InstanceNorm(3), (2, 3, 4, 2))],
)
def test_normalization_gradients_match_small_moves(layer, shape):
    rng = np.random.default_rng(0)
    layer.gamma.data = rng.normal(size=3)
    x = Tensor(rng.normal(size=shape), requires_grad=True)
    pull = rng.normal(size=shape)
    (layer(x) * pull).sum().backward()

    for tensor in (x, layer.gamma, layer.beta):
        expected = np.zeros_like(tensor.data)
        for index in np.ndindex(tensor.shape):
            start = tensor.data[index]
            ends = []
            for move in (1e-6, -1e-6):
                tensor.data[index] = start + move
                ends.append((layer(x).data * pull).sum())
            tensor.data[index] = start
            expected[index] = (ends[0] - ends[1]) / 2e-6
        np.testing.assert_allclose(tensor.grad, expected, atol=1e-6)


def test_batchnorm_refuses_images():
    with pytest.raises(ValueError, match="shape"):
        BatchNorm(8)(Tensor(np.ones((4, 3, 8, 8))))


def test_text_features_keep_their_numbers_in_another_file(tmp_path: Path):
    train = load_csv(write(tmp_path / "train.csv", "red,1,a\ngreen,2,b\nblue,3,a\n"))
    test_file = write(tmp_path / "test.csv", "red,1\ngreen,2\n")
    train_part, _ = train_val_split(train, val_ratio=0.4)

    test = load_csv(test_file, target_columns=None, categories=train_part.categories)
    assert np.array_equal(test.x.numpy(), train.x.numpy()[:2])

    with pytest.raises(ValueError, match="pink"):
        load_csv(write(test_file, "pink,1\n"), target_columns=None, categories=train.categories)
    with pytest.raises(ValueError, match="no known categories"):
        load_csv(write(test_file, "red,big\n"), target_columns=None, categories=train.categories)


def test_a_column_cannot_be_both_id_and_target(tmp_path: Path):
    path = write(tmp_path / "data.csv", "1,10,100\n2,20,200\n")
    with pytest.raises(ValueError, match="both"):
        load_csv(path, id_columns=0, target_columns=-3)
    assert np.array_equal(load_csv(path, id_columns=0, target_columns=1).y.numpy(), [[10.0], [20.0]])


def test_predictions_must_match_the_ids(tmp_path: Path):
    path = write(tmp_path / "test.csv", "1,5\n2,6\n")
    with pytest.raises(ValueError, match="2 samples"):
        save_predictions(path, np.eye(3), tmp_path / "out.csv")
    save_predictions(path, Tensor(np.eye(2)), tmp_path / "out.csv", class_names=["cat", "dog"])
    assert (tmp_path / "out.csv").read_text(encoding="utf-8") == "id,class\n1,cat\n2,dog\n"


@pytest.mark.parametrize("strategy", ["quantile", "unique"])
def test_one_missing_value_does_not_hide_a_feature_from_trees(strategy: str):
    x = np.random.normal(size=(500, 1))
    y = (x[:, 0] > 0).astype(int)
    x[3] = np.nan
    tree = DecisionTreeClassifier(max_depth=3, split_strategy=strategy).fit(Tensor(x), Tensor(y))
    assert np.mean(tree.predict(Tensor(x)).numpy().argmax(axis=1) == y) > 0.98


def test_xgboost_follows_numpy_seed():
    x = Tensor(np.random.normal(size=(60, 3)))
    y = Tensor((x.numpy()[:, 0] > 0).astype(int))
    results = []
    for _ in range(2):
        np.random.seed(0)
        results.append(XGBoostClassifier(n_rounds=3, subsample=0.5).fit(x, y).predict_proba(x).numpy())
    assert np.array_equal(*results)


def test_forest_is_silent_unless_verbose(capsys):
    x, y = Tensor(np.random.normal(size=(20, 2))), Tensor(np.arange(20) % 2)
    RandomForestClassifier(n_trees=2, max_depth=2).fit(x, y)
    assert capsys.readouterr().out == ""
    RandomForestClassifier(n_trees=2, max_depth=2, verbose=True).fit(x, y)
    assert "tree 1/2" in capsys.readouterr().out


@pytest.mark.parametrize("model_class", [DecisionTreeClassifier, RegressionTreeRegressor, XGBoostClassifier])
def test_unfitted_model_cannot_be_saved(model_class):
    with pytest.raises(ValueError, match=f"unfitted {model_class.__name__}"):
        model_to_dict(model_class())


def test_tree_with_float32_features_predicts_the_same_once_loaded():
    x = Tensor(np.random.normal(size=(400, 2)).astype(np.float32))
    y = Tensor((x.numpy()[:, 0] * x.numpy()[:, 1] > 0).astype(int))
    tree = DecisionTreeClassifier().fit(x, y)
    loaded = model_from_dict(model_to_dict(tree))
    assert np.array_equal(loaded.predict_proba(x).numpy(), tree.predict_proba(x).numpy())
