from collections import deque
from pathlib import Path
import numpy as np
import torch
from torch import nn
from src.utils.policies import greedy_policy, epsilon_greedy_policy
import tqdm

from src.environment import MCEnv
from src.utils.training_utils import TrainingLog
from src.models.dqn import config


class ReplayBuffer:
    def __init__(self, capacity=50000, seed=50):
        self.buffer = deque(maxlen=capacity)
        self.rng = np.random.default_rng(seed)

    def push(self, state, action, reward, next_state, terminated):
        """ Store a transition in the replay buffer (copied so original not modified). """
        # (states, actions, rewards, next_states, terminated)
        self.buffer.append((np.asarray(state, dtype=np.float32).copy(),
                            int(action), 
                            float(reward),
                            np.asarray(next_state, dtype=np.float32).copy(),
                            bool(terminated))
        )

    def sample(self, batch_size, device="cpu"):
        """ Sample a batch of transitions from the replay buffer. """
        indices = self.rng.choice(len(self.buffer), size=batch_size, replace=False) # random indices (no replacement/duplicates)
        states, actions, rewards, next_states, terminated = zip(*(self.buffer[int(i)] for i in indices)) # extract transitions
        return ( # convert to torch tensors (for PyTorch)
            torch.as_tensor(np.stack(states), device=device),
            torch.as_tensor(actions, dtype=torch.long, device=device),
            torch.as_tensor(rewards, dtype=torch.float32, device=device),
            torch.as_tensor(np.stack(next_states), device=device),
            torch.as_tensor(terminated, dtype=torch.bool, device=device),
        )

    def __len__(self):
        """ Return the current size of the replay buffer. """
        return len(self.buffer)


class QNetwork(nn.Module):
    def __init__(self, s_size=34, a_size=6, h_size=64):
        # 34 → 64 → 64 → 6 MLP
        super().__init__()
        self.fc1 = nn.Linear(s_size, h_size) # input (34) -> hidden (64 )
        self.fc2 = nn.Linear(h_size, h_size) # hidden (64) -> hidden (64)
        self.fc3 = nn.Linear(h_size, a_size) # hidden (64) -> output (6)

    def forward(self, x):
        """ Forward pass through Q-network (using ReLU activation). """
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


class DQN:
    def __init__(self, s_size=34, a_size=6, h_size=64, lr=1e-3, gamma=0.99,
                 epsilon=1.0, batch_size=64, buffer_capacity=50000,
                 target_update_freq=200, learning_starts=500, device=None, seed=50, metadata=None):
        # validate params
        if batch_size < 1 or buffer_capacity < batch_size or target_update_freq < 1 or learning_starts < 0:
            raise ValueError("Invalid replay buffer or update settings")

        # network dimensions and hyperparameters
        self.s_size, self.a_size, self.h_size = s_size, a_size, h_size
        self.gamma, self.epsilon = gamma, epsilon
        self.batch_size, self.learning_starts = batch_size, learning_starts
        self.target_update_freq = target_update_freq

        # auto-pick cuda when available if no device was passed - for Colab
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.metadata = metadata # for checkpoint
        self.rng = np.random.default_rng(seed) # for epislon-greedy

        # build Q-network and target network
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.q_net = QNetwork(s_size, a_size, h_size).to(self.device)
            self.target_net = QNetwork(s_size, a_size, h_size).to(self.device)

        # target net = exact copy of the Q-network (updated periodically)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.requires_grad_(False)
        self.target_net.eval()

        # optimizer for Q-network (how much to change weights)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)

        # replay buffer for experience replay
        self.replay_buffer = ReplayBuffer(buffer_capacity, seed=seed)

        # counters
        self.updates = 0 # for periodic target network updates
        self.transitions = 0 # for replay buffer warmup (learning_starts)

    @torch.no_grad()
    def act(self, observation, *, explore=False):
        """ Return an action for the given observation. """
        # get Q-values for the current state
        state = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        values = self.q_net(state)[0].cpu().numpy()

        if explore:
            return epsilon_greedy_policy(values, self.epsilon, self.rng)
        return greedy_policy(values, self.rng)

    def remember(self, state, action, reward, next_state, terminated):
        """ Store a transition in the replay buffer. """
        self.replay_buffer.push(state, action, reward, next_state, terminated)
        self.transitions += 1

    def update(self):
        """ Update the Q-network using a batch of transitions from the replay buffer. """
        # skip update if not enough transitions in buffer or before learning starts
        if len(self.replay_buffer) < self.batch_size or self.transitions < self.learning_starts:
            return None

        # sample a random batch of transitions from the replay buffer
        states, actions, rewards, next_states, terminated = self.replay_buffer.sample(self.batch_size, self.device)

        # compute predicted Q-values 
        predicted = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # compute target
        with torch.no_grad():
            # Bellman: Q(s,a) = r + γ * max_a' Q_target(s',a')
            # if terminated (lava/done), then Q(s,a) = r (no future reward)
            future = self.target_net(next_states).max(dim=1).values
            targets = rewards + self.gamma * (~terminated).float() * future

        # compute loss (Huber loss)
        loss = nn.functional.smooth_l1_loss(predicted, targets)

        # clear gradients from previous step
        self.optimizer.zero_grad()

        # backpropagate to compute gradients
        loss.backward()

        # cap gradient norm at 10 to avoid exploding gradients
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)

        # update Q-network parameters using gradients
        self.optimizer.step()

        # update target network periodically
        self.updates += 1
        if self.updates % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        # return the loss value for logging
        return float(loss.item())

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
            for episode in tqdm.tqdm(range(n_episodes), desc="DQN training loop"):
                self.epsilon = config.MIN_EPSILON + (config.MAX_EPSILON - config.MIN_EPSILON) * np.exp(-config.DECAY_RATE * episode)
                state, _ = env.reset(seed=config.SEED + episode)
                total = 0.0
                losses = []
                while True:
                    # get action
                    action = self.act(state, explore=True)
    
                    # take step in environment
                    next_state, reward, terminated, truncated, info = env.step(action)
    
                    # store transition in replay buffer
                    self.remember(state, action, reward, next_state, terminated)
    
                    # update Q-network using a batch of transitions
                    loss = self.update()
    
                    # record loss for logging
                    if loss is not None:
                        losses.append(loss)
    
                    # update state and total reward
                    total += reward
                    state = next_state
    
                    # end episode if terminated (lava/done) or truncated (max steps)
                    if terminated or truncated:
                        break
                    
                # record training log for this episode
                log.record(episode + 1, n_episodes, total, info, truncated, self.epsilon,
                            float(np.mean(losses)) if losses else None)
                scores.append(total)
        finally:
            log.close()
        return scores

    def save(self, path):
        """ Save the DQN checkpoint to the given path. """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format": 1, "architecture": [self.s_size, self.a_size, self.h_size],
                    "metadata": self.metadata, "weights": self.q_net.state_dict()}, path)

    def load(self, path):
        """ Load the DQN checkpoint from the given path. """
        data = torch.load(path, map_location=self.device, weights_only=True)
        if (data.get("format") != 1 or data.get("architecture") != [self.s_size, self.a_size, self.h_size]
                or data.get("metadata") != self.metadata):
            raise ValueError("DQN checkpoint architecture/cave mismatch; use matching settings")
        self.q_net.load_state_dict(data["weights"])
        self.target_net.load_state_dict(self.q_net.state_dict())
