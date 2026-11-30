import json
from pathlib import Path
import numpy as np
from src.models.random_agent import RandomAgent
from src.utils.policies import greedy_policy, epsilon_greedy_policy
import tqdm

from src.environment import MCEnv
from src.utils.training_utils import TrainingLog
from src.models.q_learning import config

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
        # Read scores without adding unseen states during evaluation.
        values = self.q.get(self.state_key(observation), np.zeros(self.n_actions))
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

    def train(self,
            env : MCEnv,
            n_episodes : int=config.TRAIN_EPISODES,
            log_interval : int=config.LOG_EVERY,
            log_path : Path=None,
            disp : bool=True) -> list[int]:
        """
        params
            n_episodes      : how many episodes to use for training
            log_interval    : log after this many steps
            log_path        : path where to store the training log
            disp            : if True, prints training log
        returns
            scores          : list of the total rewards per episode
        """
        if n_episodes < 1:
            raise ValueError("episodes must be positive")

        scores = []
        
        # setup training log
        log = TrainingLog(path=log_path, every=log_interval, disp=disp)
        
        try:
            for episode in tqdm.tqdm(range(n_episodes), desc="Q-Learning training loop"):
                self.epsilon = config.MIN_EPSILON + (config.MAX_EPSILON - config.MIN_EPSILON) * np.exp(-config.DECAY_RATE * episode)
                state, _ = env.reset(seed=config.SEED + episode)
                total = 0.0
                while True:
                    # choose action
                    action = self.act(state, explore=True)
    
                    # step in environment
                    next_state, reward, terminated, truncated, info = env.step(action)
    
                    # update Q-table with observed transition
                    self.update(state, action, reward, next_state, terminated, truncated)
    
                    # update state and total reward
                    total += reward
                    state = next_state
    
                    # end episode if terminated (lava/done) or truncated (max steps)
                    if terminated or truncated:
                        break
    
                # record training log for this episode
                log.record(episode + 1, n_episodes, total, info, truncated, self.epsilon)
                scores.append(total)
        finally:
            log.close()
        return scores

    def save(self, path):
        """ Save the Q-table / checkpoint to the given path. """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, metadata=json.dumps(self.metadata),
                 states=np.array(list(self.q), dtype=np.int64).reshape(-1, 34),
                 values=np.array(list(self.q.values())).reshape(-1, self.n_actions))

    def load(self, path):
        """ Load the Q-table / checkpoint from the given path. """
        with np.load(path, allow_pickle=False) as data:
            if json.loads(str(data["metadata"])) != self.metadata:
                raise ValueError("Q-table cave metadata mismatch; use the matching cave or retrain")
            if data["states"].shape != (len(data["values"]), 34) or data["values"].shape[1:] != (self.n_actions,):
                raise ValueError("Invalid Q-table shapes")
            self.q = {tuple(state): values.copy() for state, values in zip(data["states"], data["values"])}
