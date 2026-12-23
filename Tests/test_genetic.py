import numpy as np
import pytest

from Core.activation import relu, tanh
from Core.layer import Linear
from Core.model import NeuralNetwork
from Core.tensor import Tensor
from Evolution import GeneticAlgorithm
from Export.model_io import load_model, save_model


def make_model() -> NeuralNetwork:
    return NeuralNetwork([Linear(2, 6)]).add(tanh).add(Linear(6, 1))


def test_learns_xor_without_gradient() -> None:
    x = Tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([[0.0], [1.0], [1.0], [0.0]])
    evolution = GeneticAlgorithm(make_model, population=100, seed=0)

    def scores() -> list[float]:
        return [-float(np.mean((evolution.model(i)(x).numpy() - y) ** 2)) for i in range(100)]

    best = [max(scores())]
    for _ in range(80):
        evolution.step(scores())
        best.append(max(scores()))

    assert best == sorted(best)  # the elite never gets worse
    assert best[0] < -0.1 and best[-1] > -0.01
    assert evolution.generation == 80
    np.testing.assert_array_equal(np.round(evolution.model(0)(x).numpy()), y)


def test_elite_first_and_unchanged() -> None:
    evolution = GeneticAlgorithm(make_model, population=5, elite=2, seed=0)
    before = evolution.genomes.copy()
    evolution.step([1.0, -3.0, 7.0, 7.0, 0.0])
    np.testing.assert_array_equal(evolution.genomes[:2], before[2:4])
    assert evolution.genomes.shape == before.shape


def test_children_mix_two_parents_weight_by_weight() -> None:
    evolution = GeneticAlgorithm(make_model, population=50, elite=0, crossover_rate=1.0, mutation_rate=0.0, seed=0)
    evolution.genomes = np.repeat(np.arange(50.0)[:, None], evolution.genomes.shape[1], axis=1)
    evolution.step(np.arange(50))
    parents = [len(np.unique(child)) for child in evolution.genomes]
    assert max(parents) == 2
    assert evolution.genomes.mean() > 30  # the best are chosen more often than the average, 24.5


def test_mutation_moves_the_asked_share_of_weights() -> None:
    evolution = GeneticAlgorithm(
        lambda: NeuralNetwork([Linear(20, 20)]), population=200, elite=0, crossover_rate=0.0,
        mutation_rate=0.1, mutation_size=0.5, seed=0,
    )
    evolution.genomes[:] = 0.0
    evolution.step(np.zeros(200))
    moved = evolution.genomes[evolution.genomes != 0]
    assert moved.size / evolution.genomes.size == pytest.approx(0.1, abs=0.01)
    assert moved.std() == pytest.approx(0.5, abs=0.02)


def test_equal_scores_do_not_favor_anyone() -> None:
    evolution = GeneticAlgorithm(make_model, population=2000, elite=0, crossover_rate=0.0, mutation_rate=0.0, seed=0)
    evolution.genomes[:] = np.arange(2000.0)[:, None]
    evolution.step(np.full(2000, -5.0))
    assert evolution.genomes[:, 0].mean() == pytest.approx(999.5, abs=50)


def test_same_seed_same_result_and_global_random_untouched() -> None:
    def run() -> np.ndarray:
        evolution = GeneticAlgorithm(make_model, population=10, seed=3)
        for _ in range(3):
            evolution.step(evolution.genomes.sum(axis=1))
        return evolution.genomes

    np.random.seed(1)
    expected = np.random.random()
    np.random.seed(1)
    first = run()
    assert np.random.random() == expected
    np.testing.assert_array_equal(first, run())


def test_model_follows_its_genome_and_can_be_saved(tmp_path) -> None:
    evolution = GeneticAlgorithm(lambda: NeuralNetwork([Linear(2, 3)]).add(relu), population=4, seed=0)
    model = evolution.model(2)
    weight, bias = evolution.genomes[2, :6].reshape(2, 3), evolution.genomes[2, 6:]
    x = np.array([[0.5, -1.0]])
    np.testing.assert_allclose(model(Tensor(x)).numpy(), np.maximum(0, x @ weight + bias))

    loaded = load_model(save_model(model, tmp_path / "bird.json"))
    np.testing.assert_allclose(loaded(Tensor(x)).numpy(), model(Tensor(x)).numpy())

    model.parameters()[0].data += 1.0  # its own copy
    np.testing.assert_array_equal(evolution.genomes[2, :6].reshape(2, 3), weight)


def test_refuses_bad_scores() -> None:
    evolution = GeneticAlgorithm(make_model, population=4)
    with pytest.raises(ValueError, match="shape"):
        evolution.step([1.0, 2.0])
    with pytest.raises(ValueError, match="NaN"):
        evolution.step([1.0, 2.0, 3.0, float("nan")])
    with pytest.raises(ValueError, match="elite"):
        GeneticAlgorithm(make_model, population=4, elite=4)
