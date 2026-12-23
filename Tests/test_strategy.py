import numpy as np
import pytest

from Core.activation import tanh
from Core.layer import Linear
from Core.model import NeuralNetwork
from Core.tensor import Tensor
from Evolution import EvolutionStrategy
from Export.model_io import load_model, save_model


def make_model() -> NeuralNetwork:
    return NeuralNetwork([Linear(2, 6)]).add(tanh).add(Linear(6, 1))


def outputs(genomes: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Every copy at once: 12 weights and 6 biases, then 6 weights and 1 bias."""
    hidden = np.tanh(x @ genomes[:, :12].reshape(-1, 2, 6) + genomes[:, None, 12:18])
    return hidden @ genomes[:, 18:24, None] + genomes[:, None, 24:]


def test_learns_xor_without_gradient(tmp_path) -> None:
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([[0.0], [1.0], [1.0], [0.0]])
    evolution = EvolutionStrategy(make_model, seed=0)
    for _ in range(400):
        evolution.step(-((outputs(evolution.genomes, x) - y) ** 2).mean(axis=(1, 2)))
    assert evolution.generation == 400
    model = evolution.model()
    np.testing.assert_allclose(model(Tensor(x)).numpy(), y, atol=0.2)
    np.testing.assert_allclose(model(Tensor(x)).numpy(), outputs(evolution.center.data[None], x)[0], atol=1e-5)
    save_model(model, tmp_path / "best.json")
    np.testing.assert_allclose(load_model(tmp_path / "best.json")(Tensor(x)).numpy(), model(Tensor(x)).numpy(), atol=1e-6)


def test_same_seed_same_result_and_numpy_seed_untouched() -> None:
    before = np.random.get_state()[1].copy()
    runs = [EvolutionStrategy(make_model, pairs=5, seed=3) for _ in range(2)]
    np.testing.assert_array_equal(np.random.get_state()[1], before)
    for run in runs:
        run.step(np.arange(10))
    np.testing.assert_array_equal(runs[0].genomes, runs[1].genomes)


def test_equal_scores_do_not_move_the_center() -> None:
    evolution = EvolutionStrategy(make_model, pairs=5, seed=0)
    before = evolution.center.data.copy()
    evolution.step(np.zeros(10))
    np.testing.assert_array_equal(evolution.center.data, before)


def test_the_model_is_a_copy() -> None:
    evolution = EvolutionStrategy(make_model, pairs=5, seed=0)
    model = evolution.model()
    before = model.parameters()[0].data.copy()
    evolution.step(np.arange(10))
    np.testing.assert_array_equal(model.parameters()[0].data, before)


@pytest.mark.parametrize("scores", [np.zeros(9), np.full(10, np.nan)])
def test_refuses_bad_scores(scores: np.ndarray) -> None:
    with pytest.raises(ValueError):
        EvolutionStrategy(make_model, pairs=5, seed=0).step(scores)


@pytest.mark.parametrize("wrong", [{"pairs": 0}, {"spread": 0}, {"weight_decay": -1}])
def test_refuses_bad_settings(wrong: dict) -> None:
    with pytest.raises(ValueError):
        EvolutionStrategy(make_model, **wrong)
