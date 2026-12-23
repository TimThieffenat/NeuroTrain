"""Q-learning with a table: learning which action pays in each state, by trial and error."""

import numpy as np


class QLearning:
    """One number per state and action in ``table``: the reward to expect, later rewards counting less.

        agent = QLearning(states=64, actions=4, seed=0)
        while not done:
            action = agent.act(state, exploration=0.1)
            next_state, reward, done = play(action)
            agent.learn(state, action, reward, next_state, done)
            state = next_state

    Only for a small number of states: nothing learned in one state helps in another.
    """

    def __init__(self, states: int, actions: int, learning_rate: float = 0.5, discount: float = 0.95, seed: int | None = None):
        if states < 1 or actions < 1:
            raise ValueError("states and actions must be >= 1")
        if not 0 < learning_rate <= 1:
            raise ValueError("learning_rate must be above 0 and at most 1")
        if not 0 <= discount <= 1:
            raise ValueError("discount must be between 0 and 1")

        self.learning_rate = learning_rate
        self.discount = discount
        self.table = np.zeros((states, actions))
        self._rng = np.random.default_rng(seed)

    def act(self, state: int, exploration: float = 0.0) -> int:
        """The best known action, or a random one with a probability of ``exploration``. Equal actions have equal chances."""

        values = self.table[state]
        if exploration > 0 and self._rng.random() < exploration:
            return int(self._rng.integers(len(values)))
        return int(self._rng.choice(np.flatnonzero(values == values.max())))

    def learn(self, state: int, action: int, reward: float, next_state: int, done: bool = False) -> float:
        """Move one number of the table toward what was just seen. Returns the error before the correction."""

        goal = reward if done else reward + self.discount * self.table[next_state].max()
        error = goal - self.table[state, action]
        self.table[state, action] += self.learning_rate * error
        return float(error)
