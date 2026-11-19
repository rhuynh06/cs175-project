""" USED FOR MVP, 2D Q-learning """

import numpy as np
from src.models.random_agent import RandomAgent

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
        if explore:
            return epsilon_greedy_policy(self, observation, self.epsilon)
        return greedy_policy(self, observation)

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
        """ Save the Q-table to a file. """
        np.savez(path, states=np.array(list(self.q), dtype=np.int64).reshape(-1, 4),
                 values=np.array(list(self.q.values())).reshape(-1, self.n_actions))

    def load(self, path):
        """ Load the Q-table from a file. """
        with np.load(path, allow_pickle=False) as data:
            self.q = {tuple(state): values.copy()
                      for state, values in zip(data['states'], data['values'])}

def greedy_policy(agent, observation):
    # get all Q-values for observation (default=0)
    values = agent.q.get(tuple(observation), np.zeros(agent.n_actions))
    # pick highest Q-value action (break ties randomly)
    best_actions = np.flatnonzero(values == values.max())
    action = agent.rng.choice(best_actions)
    return int(action)

def epsilon_greedy_policy(agent, observation, epsilon):
    random_num = agent.rng.random()

    # explore (0,ε): random action with probability epsilon
    if random_num < epsilon:
        return int(agent.rng.integers(agent.n_actions))

    # exploit (ε,1): action with highest Q-value
    return greedy_policy(agent, observation)
