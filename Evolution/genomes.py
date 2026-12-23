"""Shared by the evolution algorithms: a network as one row of numbers, called its genome."""

import copy
from contextlib import contextmanager
from typing import Iterator

import numpy as np

from Core.model import NeuralNetwork


def to_genome(model: NeuralNetwork) -> np.ndarray:
    """All the weights of a network in one row, in the order of ``model.parameters()``."""

    return np.concatenate([parameter.data.ravel() for parameter in model.parameters()])


def from_genome(template: NeuralNetwork, genome: np.ndarray) -> NeuralNetwork:
    """A new network like ``template``, with the weights of ``genome``."""

    model = copy.deepcopy(template)
    start = 0
    for parameter in model.parameters():
        size = parameter.data.size
        parameter.data = genome[start : start + size].reshape(parameter.data.shape).copy()
        start += size
    return model


@contextmanager
def layer_seed(seed: int | None) -> Iterator[None]:
    """Layers draw their first weights from np.random: seed it for them, then give it back as it was."""

    if seed is None:
        yield
        return
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def check_scores(scores: np.ndarray | list[float], size: int) -> np.ndarray:
    """One number per network, as an array."""

    scores = np.asarray(scores, dtype=float)
    if scores.shape != (size,):
        raise ValueError(f"scores must have shape ({size},), got {scores.shape}")
    if np.isnan(scores).any():
        raise ValueError("scores contains NaN")
    return scores
