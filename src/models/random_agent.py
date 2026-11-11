import numpy as np

class RandomAgent:
    def __init__(self, n_actions, seed=None):
        """ Initialize a random agent with a given number of actions. """
        if not isinstance(n_actions, int) or n_actions < 1:
            raise ValueError("n_actions must be a positive integer")
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, observation, *, explore=False):
        """ Return a random action from the action space. """
        return int(self.rng.integers(self.n_actions))
