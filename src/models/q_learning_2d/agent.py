""" USED FOR MVP, 2D Q-learning """

import numpy as np
from src.models.random_agent import RandomAgent
from src.utils.policies import greedy_policy, epsilon_greedy_policy

class QLearningAgent(RandomAgent):
    def __init__(self, n_actions, *, alpha=0.2, gamma=0.95, epsilon=0.2, seed=None):
        super().__init__(n_actions, seed)
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.q = {}

    def values(self, observation):
        """ Return the Q-values for given observation. """
        key = tuple(observation) # (agent cell, diamond cell, lava1 cell, lava2 cell)
        return self.q.setdefault(key, np.zeros(self.n_actions)) # unseen = 0

    def act(self, observation, *, explore=False):
        """ Return action based on observation. """
        # Read scores without adding unseen states during evaluation.
        values = self.q.get(tuple(observation), np.zeros(self.n_actions))
        if explore:
            return epsilon_greedy_policy(values, self.epsilon, self.rng)
        return greedy_policy(values, self.rng)

    def update(self, observation, action, reward, next_observation, terminated, truncated):
        """ Update the Q-table based on the observed transition (s, a, r, s'). """
        # Q(s, a) <- Q(s, a) + alpha * (reward + gamma * max_a' Q(s', a') - Q(s, a))
        if terminated: # no future reward
            target = reward
        else: # future reward discounted by gamma
            target = reward + self.gamma * self.values(next_observation).max()

        # update Q-value for the current state-action pair
        values = self.values(observation)
        values[action] += self.alpha * (target - values[action])

    def save(self, path):
        """ Save the Q-table to the given path. """
        np.savez(path, states=np.array(list(self.q), dtype=np.int64).reshape(-1, 4),
                 values=np.array(list(self.q.values())).reshape(-1, self.n_actions))

    def load(self, path):
        """ Load the Q-table from the given path. """
        with np.load(path, allow_pickle=False) as data:
            self.q = {tuple(state): values.copy()
                      for state, values in zip(data['states'], data['values'])}
