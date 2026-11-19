import numpy as np


def greedy_policy(values, rng):
    """ Pick highest Q-value action (break ties randomly). """
    best_actions = np.flatnonzero(values == values.max())
    return int(rng.choice(best_actions))


def epsilon_greedy_policy(values, epsilon, rng):
    """ Explore with probability epsilon; otherwise choose a best action. """
    # explore (0,ε): random action with probability epsilon
    if rng.random() < epsilon:
        return int(rng.integers(len(values)))

     # exploit (ε,1): action with highest Q-value
    return greedy_policy(values, rng)