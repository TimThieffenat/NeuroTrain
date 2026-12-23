"""Evolution strategy: one network that moves towards the best of its slightly different copies, without any gradient."""

import copy
from typing import Callable

import numpy as np

from Core.model import NeuralNetwork
from Core.optimizer import Adam
from Core.tensor import Tensor


class EvolutionStrategy:
    """Evolve the weights of one network (Salimans et al., 2017, arXiv 1703.03864).

    ``GeneticAlgorithm`` keeps the best networks of a population. This one keeps a single network, the center: at each
    generation, copies with a little noise are scored, and Adam moves the center towards the noise of the best ones.
    It suits smooth problems with many weights, such as learning to walk.

        evolution = EvolutionStrategy(make_model, pairs=64, seed=0)
        for _ in range(400):
            evolution.step(play_all(evolution.genomes))
        save_model(evolution.model(), "best.json")

    Each row of ``genomes`` holds all the weights of one copy, in the order of ``model.parameters()``. Copies go in
    pairs with opposite noise: row ``pairs + i`` mirrors row ``i``.

    Parameters
    ----------
    make_model:
        Function that returns a new network, the first center.
    pairs:
        Pairs of copies per generation.
    spread:
        Standard deviation of the noise.
    lr:
        Learning rate of Adam. ``evolution.optimizer.lr`` can change along the way.
    weight_decay:
        Pulls the weights towards zero.
    seed:
        Makes the first network and the noise reproducible.
    """

    def __init__(
        self,
        make_model: Callable[[], NeuralNetwork],
        pairs: int = 50,
        spread: float = 0.1,
        lr: float = 0.03,
        weight_decay: float = 0.0,
        seed: int | None = None,
    ):
        if pairs < 1:
            raise ValueError("pairs must be >= 1")
        if spread <= 0:
            raise ValueError("spread must be > 0")
        if weight_decay < 0:
            raise ValueError("weight_decay must be >= 0")

        self.pairs = pairs
        self.spread = spread
        self.weight_decay = weight_decay
        self.generation = 0
        self._rng = np.random.default_rng(seed)

        # Layers draw their first weights from np.random: seed it for them, then give it back as it was.
        state = np.random.get_state()
        if seed is not None:
            np.random.seed(seed)
        self._template = make_model()
        if seed is not None:
            np.random.set_state(state)
        weights = np.concatenate([parameter.data.ravel() for parameter in self._template.parameters()])
        self.center = Tensor(weights, requires_grad=True)
        self.optimizer = Adam([self.center], lr=lr)
        self._draw()

    def _draw(self) -> None:
        self._noise = self._rng.normal(0.0, 1.0, (self.pairs, self.center.data.size))
        moves = self.spread * self._noise
        self.genomes = np.concatenate([self.center.data + moves, self.center.data - moves])

    def step(self, scores: np.ndarray | list[float]) -> None:
        """Move the center, then draw new copies. ``scores`` has one number per row of ``genomes``, higher is better."""

        scores = np.asarray(scores, dtype=float)
        if scores.shape != (2 * self.pairs,):
            raise ValueError(f"scores must have shape ({2 * self.pairs},), got {scores.shape}")
        if np.isnan(scores).any():
            raise ValueError("scores contains NaN")

        # Only the order counts, from -0.5 for the worst copy to 0.5 for the best. Equal scores share their rank.
        _, place, equals = np.unique(scores, return_inverse=True, return_counts=True)
        ranks = (np.cumsum(equals) - (equals + 1) / 2)[place] / (2 * self.pairs - 1) - 0.5
        climb = (ranks[: self.pairs] - ranks[self.pairs :]) @ self._noise / (2 * self.pairs * self.spread)
        self.center.grad = self.weight_decay * self.center.data - climb
        self.optimizer.step()
        self.generation += 1
        self._draw()

    def model(self) -> NeuralNetwork:
        """The network of the center, on its own: evolving further does not change it."""

        model = copy.deepcopy(self._template)
        start = 0
        for parameter in model.parameters():
            size = parameter.data.size
            parameter.data = self.center.data[start : start + size].reshape(parameter.data.shape).copy()
            start += size
        return model
