import numpy as np
import pytest

from Reinforcement import QLearning


def walk(agent: QLearning, exploration: float) -> int:
    """A corridor of 6 squares, with a reward at the right end. Returns the number of steps."""

    state = steps = 0
    while state < 5:
        action = agent.act(state, exploration)
        after = max(0, state + (1 if action else -1))
        agent.learn(state, action, float(after == 5), after, done=after == 5)
        state = after
        steps += 1
    return steps


def test_finds_the_shortest_way_and_the_right_values() -> None:
    agent = QLearning(states=6, actions=2, learning_rate=0.5, discount=0.9, seed=0)
    for _ in range(200):
        walk(agent, exploration=0.2)
    assert walk(agent, exploration=0.0) == 5
    np.testing.assert_allclose(agent.table[:5, 1], 0.9 ** np.arange(4, -1, -1), rtol=1e-3)
    np.testing.assert_array_equal(agent.table[5], 0)  # nothing is learned after the end


def test_one_correction() -> None:
    agent = QLearning(states=2, actions=2, learning_rate=0.25, discount=0.5)
    agent.table[1] = [2.0, 4.0]
    assert agent.learn(0, 1, reward=1.0, next_state=1) == 3.0
    assert agent.table[0, 1] == 0.75
    assert agent.learn(0, 0, reward=1.0, next_state=1, done=True) == 1.0  # what comes next no longer counts
    assert agent.table[0, 0] == 0.25


def test_equal_actions_have_equal_chances_and_the_best_one_wins() -> None:
    agent = QLearning(states=1, actions=4, seed=0)
    agent.table[0] = [1.0, 0.0, 1.0, 0.0]
    drawn = np.bincount([agent.act(0) for _ in range(2000)], minlength=4)
    assert drawn[1] == drawn[3] == 0
    assert drawn[0] == pytest.approx(1000, abs=100)
    explored = np.bincount([agent.act(0, exploration=1.0) for _ in range(2000)], minlength=4)
    assert explored.min() > 400


def test_same_seed_same_table() -> None:
    def table() -> np.ndarray:
        agent = QLearning(states=6, actions=2, seed=4)
        for _ in range(5):
            walk(agent, exploration=0.3)
        return agent.table

    np.testing.assert_array_equal(table(), table())


def test_refuses_bad_settings() -> None:
    with pytest.raises(ValueError, match="states"):
        QLearning(states=0, actions=2)
    with pytest.raises(ValueError, match="learning_rate"):
        QLearning(states=1, actions=2, learning_rate=0)
    with pytest.raises(ValueError, match="discount"):
        QLearning(states=1, actions=2, discount=1.5)
