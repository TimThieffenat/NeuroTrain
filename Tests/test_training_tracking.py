"""Tests for early stopping, history files, best models and resuming."""

import json

import numpy as np
import pytest

from Core.activation import relu
from Core.dropout import Dropout
from Core.layer import Linear
from Core.loss import mse_loss
from Core.model import NeuralNetwork
from Core.normalization import BatchNorm
from Core.optimizer import SGD, Adam
from Core.tensor import Tensor
from Data.dataset import Dataset
from Export.model_io import load_model, model_from_dict, model_to_dict, save_model
from Train.tracking import EarlyStopping, save_history
from Train.train import Trainer


def make_dataset() -> Dataset:
    x = np.random.randn(64, 2)
    return Dataset(Tensor(x), Tensor(x[:, :1] * 2.0))


def make_model() -> NeuralNetwork:
    return NeuralNetwork([Linear(2, 8), BatchNorm(8)]).add(relu).add(Linear(8, 1))


def test_early_stopping_follows_a_score_to_maximize():
    stopper = EarlyStopping(patience=2, mode="max")
    assert [stopper.update(score) for score in (1.0, 5.0, 4.0)] == [True, True, False]
    assert not stopper.should_stop
    stopper.update(5.0)
    assert stopper.should_stop
    assert stopper.best == 5.0


def test_early_stopping_never_takes_nan_as_best():
    stopper = EarlyStopping(patience=1)
    assert not stopper.update(float("nan"))
    assert stopper.should_stop


@pytest.mark.parametrize("options", [{"patience": 0}, {"min_delta": -1.0}, {"mode": "best"}])
def test_early_stopping_refuses_bad_options(options):
    with pytest.raises(ValueError):
        EarlyStopping(**options)


def test_save_history_writes_json_a_browser_can_read(tmp_path):
    path = save_history([{"epoch": 1, "loss": float("nan")}, {"epoch": 2, "loss": np.float64(0.5)}], tmp_path / "a" / "h.json")
    assert "NaN" not in path.read_text("utf-8")
    assert json.loads(path.read_text("utf-8")) == [{"epoch": 1, "loss": None}, {"epoch": 2, "loss": 0.5}]


def test_trainer_writes_history_and_best_model_for_a_score(tmp_path):
    scores = iter([1.0, 9.0, 3.0, 2.0, 1.0])
    seen = []

    def score(model):
        seen.append(model(Tensor(np.ones((1, 2)))).numpy().copy())
        return next(scores)

    data, model = make_dataset(), make_model()
    trainer = Trainer(model, mse_loss, Adam(model.parameters()))
    history = trainer.train(
        data, data, epochs=5, verbose=False, early_stopping=True, patience=2,
        score_fn=score, monitor="score", mode="max",
        history_path=tmp_path / "history.json", best_model_path=tmp_path / "best.json",
    )

    assert [row["score"] for row in history] == [1.0, 9.0, 3.0, 2.0]
    assert json.loads((tmp_path / "history.json").read_text("utf-8")) == history
    # Second epoch: the best one, normalization statistics included.
    one = Tensor(np.ones((1, 2)))
    assert np.allclose(load_model(tmp_path / "best.json")(one).numpy(), seen[1])
    assert np.allclose(model.predict(one).numpy(), seen[1])


def test_trainer_stops_when_the_loss_is_invalid():
    np.seterr(all="ignore")
    try:
        data = make_dataset()
        model = NeuralNetwork([Linear(2, 8)]).add(relu).add(Linear(8, 1))
        history = Trainer(model, mse_loss, SGD(model.parameters(), lr=1e6)).train(data, data, epochs=200, verbose=False)
    finally:
        np.seterr(all="warn")
    assert len(history) < 200
    assert all(np.isfinite(p.data).all() for p in model.parameters())


def test_trainer_lowers_the_learning_rate():
    data, model = make_dataset(), make_model()
    optimizer = Adam(model.parameters(), lr=0.01)
    history = Trainer(model, mse_loss, optimizer).train(data, data, epochs=3, verbose=False, final_lr=0.001)
    assert np.allclose([row["lr"] for row in history], [0.01, 0.0055, 0.001])


def test_trainer_with_a_single_epoch_keeps_the_learning_rate():
    data, model = make_dataset(), make_model()
    optimizer = Adam(model.parameters(), lr=0.01)
    Trainer(model, mse_loss, optimizer).train(data, data, epochs=1, verbose=False, final_lr=0.001)
    assert optimizer.lr == 0.01


def test_trainer_refuses_an_unknown_metric():
    data, model = make_dataset(), make_model()
    with pytest.raises(ValueError, match="val_mse"):
        Trainer(model, mse_loss).train(data, data, epochs=1, verbose=False, save_metrics=["val_mse"])


def test_resumed_training_matches_uninterrupted_training(tmp_path):
    data = make_dataset()
    options = dict(verbose=False, shuffle=False, restore_best_weights=False)

    def trainer():
        np.random.seed(1)
        model = make_model()
        return Trainer(model, mse_loss, Adam(model.parameters(), lr=0.01))

    full = trainer()
    full.train(data, data, epochs=6, **options)

    first = trainer()
    first.train(data, data, epochs=3, **options)
    first.save_checkpoint(tmp_path / "checkpoint.json")
    second = trainer()
    second.load_checkpoint(tmp_path / "checkpoint.json")
    history = second.train(data, data, epochs=3, **options)

    assert [row["epoch"] for row in history] == [1, 2, 3, 4, 5, 6]
    for a, b in zip(full.model.parameters(), second.model.parameters()):
        assert np.array_equal(a.data, b.data)


def test_resuming_does_not_replace_a_better_model(tmp_path):
    data, model = make_dataset(), make_model()
    options = dict(verbose=False, monitor="score", mode="max", best_model_path=tmp_path / "best.json")
    trainer = Trainer(model, mse_loss, Adam(model.parameters()))
    trainer.train(data, data, epochs=1, score_fn=lambda _: 9.0, **options)
    trainer.save_checkpoint(tmp_path / "c.json")
    best = (tmp_path / "best.json").read_text("utf-8")
    trainer.load_checkpoint(tmp_path / "c.json")
    trainer.train(data, data, epochs=2, score_fn=lambda _: 1.0, **options)
    assert (tmp_path / "best.json").read_text("utf-8") == best


def test_checkpoint_refuses_another_architecture(tmp_path):
    model = make_model()
    Trainer(model, mse_loss, Adam(model.parameters())).save_checkpoint(tmp_path / "c.json")
    other = NeuralNetwork([Linear(2, 3)])
    before = other.layers[0].weight.data.copy()
    with pytest.raises(ValueError):
        Trainer(other, mse_loss, Adam(other.parameters())).load_checkpoint(tmp_path / "c.json")
    assert np.array_equal(other.layers[0].weight.data, before)


def test_model_dict_round_trip_without_a_file():
    model = make_model()
    x = Tensor(np.random.randn(4, 2))
    copy = model_from_dict(json.loads(json.dumps(model_to_dict(model))))
    assert np.allclose(copy(x).numpy(), model.predict(x).numpy())


def test_saving_an_unknown_activation_fails_right_away(tmp_path):
    model = NeuralNetwork([Linear(2, 2)]).add(lambda x: relu(x))
    with pytest.raises(ValueError, match="activation"):
        save_model(model, tmp_path / "model.json")
    assert not (tmp_path / "model.json").exists()
