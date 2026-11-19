import json
from pathlib import Path
import numpy as np
from src.models.random_agent import RandomAgent

class QLearningAgent(RandomAgent):
    def __init__(self, metadata, *, alpha=0.2, gamma=0.99, epsilon=1.0, seed=50):
        self.metadata = metadata # {"shape": (x, y, z), "diamonds": n, "actions": m}
        super().__init__(metadata["actions"], seed)
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.q = {}

    def state_key(self, observation):
        """ Convert a normalized MCEnv observation to a discrete state key. """
        # (x, y, z), (facing_x, facing_y), (block1, ..., block27), (diamond1, diamond2) = 34 features
        obs = np.asarray(observation)
        if obs.shape != (34,):
            raise ValueError("Expected a 34-feature MCEnv observation")
        position = np.rint(obs[:3] * (np.array(self.metadata["shape"]) - 1))
        facing = np.rint(obs[3:5])
        blocks = np.rint(obs[5:32] * 4)
        diamonds = np.rint(obs[32:] * self.metadata["diamonds"])
        return tuple(np.concatenate([position, facing, blocks, diamonds]).astype(int))

    def values(self, observation):
        """ Return the Q-values for given observation. """
        key = self.state_key(observation)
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
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, metadata=json.dumps(self.metadata),
                 states=np.array(list(self.q), dtype=np.int64).reshape(-1, 34),
                 values=np.array(list(self.q.values())).reshape(-1, self.n_actions))

    def load(self, path):
        """ Load the Q-table from a file. """
        with np.load(path, allow_pickle=False) as data:
            if json.loads(str(data["metadata"])) != self.metadata:
                raise ValueError("Q-table cave metadata mismatch; use the matching cave or retrain")
            if data["states"].shape != (len(data["values"]), 34) or data["values"].shape[1:] != (self.n_actions,):
                raise ValueError("Invalid Q-table shapes")
            self.q = {tuple(state): values.copy() for state, values in zip(data["states"], data["values"])}


def greedy_policy(agent, observation):
    # get all Q-values for observation (default=0)
    values = agent.q.get(agent.state_key(observation), np.zeros(agent.n_actions))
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
