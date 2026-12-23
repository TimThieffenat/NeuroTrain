"""Genetic algorithm: a population of networks that evolves, without any gradient."""

import copy
from typing import Callable

import numpy as np

from Core.model import NeuralNetwork


class GeneticAlgorithm:
    """Evolve the weights of a network. It only needs a score for each one, such as the points won in a game.

    Each row of ``genomes`` holds all the weights of one network, in the order of ``model.parameters()``.

        evolution = GeneticAlgorithm(make_model, population=100, seed=0)
        for _ in range(50):
            evolution.step([play(evolution.model(i)) for i in range(100)])
        save_model(evolution.model(0), "best.json")

    At each generation:

    - elitism: the ``elite`` best networks go on unchanged;
    - selection: each parent is the best of ``tournament`` networks drawn at random;
    - crossover: a share ``crossover_rate`` of the children take each weight from one of two parents, the others copy one;
    - mutation: a share ``mutation_rate`` of the weights of the children move, by about ``mutation_size``.
    """

    def __init__(
        self,
        make_model: Callable[[], NeuralNetwork],
        population: int = 100,
        elite: int = 2,
        tournament: int = 3,
        crossover_rate: float = 0.5,
        mutation_rate: float = 0.1,
        mutation_size: float = 0.2,
        seed: int | None = None,
    ):
        if population < 2:
            raise ValueError("population must be >= 2")
        if not 0 <= elite < population:
            raise ValueError("elite must be >= 0 and smaller than population")
        if tournament < 1:
            raise ValueError("tournament must be >= 1")
        if not 0 <= crossover_rate <= 1 or not 0 <= mutation_rate <= 1:
            raise ValueError("crossover_rate and mutation_rate must be between 0 and 1")
        if mutation_size < 0:
            raise ValueError("mutation_size must be >= 0")

        self.elite = elite
        self.tournament = tournament
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_size = mutation_size
        self.generation = 0
        self._rng = np.random.default_rng(seed)

        # Layers draw their first weights from np.random: seed it for them, then give it back as it was.
        state = np.random.get_state()
        if seed is not None:
            np.random.seed(seed)
        models = [make_model() for _ in range(population)]
        if seed is not None:
            np.random.set_state(state)
        self._template = models[0]
        self.genomes = np.array([
            np.concatenate([parameter.data.ravel() for parameter in model.parameters()]) for model in models
        ])

    def step(self, scores: np.ndarray | list[float]) -> None:
        """Replace the population by its children. ``scores`` has one number per network, higher is better.

        The elite comes first: row 0 is the best network of the generation just scored.
        """

        scores = np.asarray(scores, dtype=float)
        size = len(self.genomes)
        if scores.shape != (size,):
            raise ValueError(f"scores must have shape ({size},), got {scores.shape}")
        if np.isnan(scores).any():
            raise ValueError("scores contains NaN")

        best = np.argsort(-scores, kind="stable")[: self.elite]
        children = size - self.elite
        # Two parents per child. Drawn at random, so that equal scores have equal chances.
        rivals = self._rng.integers(size, size=(2, children, self.tournament))
        winners = np.take_along_axis(rivals, scores[rivals].argmax(axis=2)[..., None], axis=2)[..., 0]
        first, second = self.genomes[winners]

        crossed = self._rng.random((children, 1)) < self.crossover_rate
        from_second = crossed & (self._rng.random(first.shape) < 0.5)
        young = np.where(from_second, second, first)
        moved = self._rng.random(young.shape) < self.mutation_rate
        young = young + moved * self._rng.normal(0.0, self.mutation_size, young.shape)

        self.genomes = np.concatenate([self.genomes[best], young])
        self.generation += 1

    def model(self, index: int) -> NeuralNetwork:
        """The network of one row, on its own: evolving further does not change it."""

        model = copy.deepcopy(self._template)
        start = 0
        for parameter in model.parameters():
            size = parameter.data.size
            parameter.data = self.genomes[index, start : start + size].reshape(parameter.data.shape).copy()
            start += size
        return model
