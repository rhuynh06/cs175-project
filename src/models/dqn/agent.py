# Value-based models for 3D cave maps:
# - TabularQLearning: Q-table baseline on single fixed 3D maps (like Taxi-v3)
# - DQN: PyTorch MLP with replay buffer and target network to generalize across maps

from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random


class TabularQLearning:
    """ 3D cave Q-table baseline indexed by integer info['state_id'] from MCEnv. """
    def __init__(
        self,
        state_space : int,
        action_space : int=6,
        learning_rate : float=0.1,
        gamma : float=0.99,
        max_epsilon : float=1.0,
        min_epsilon : float=0.05,
        decay_rate : float=0.005,
    ):
        self.state_space = state_space
        self.action_space = action_space
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.max_epsilon = max_epsilon
        self.min_epsilon = min_epsilon
        self.decay_rate = decay_rate

        # empty Q-table of shape (state_space, action_space)
        self.Qtable = np.zeros((state_space, action_space), dtype=np.float64)

    def greedy_policy(self, state_id):
        # pick the action (0 to 5) with the largest Q-value in row self.Qtable[state_id]
        return np.argmax(self.Qtable[state_id])

    def epsilon_greedy_policy(self, state_id, epsilon):
        # explore actions with probability epsilon (random action 0 to 5), otherwise exploit greedy_policy
        random_num = random.random() # range: [0,1)
        if random_num > epsilon:
            return self.greedy_policy(state_id)     # exploitation
        return random.randrange(self.action_space)  # exploration

    def update(self, state_id, action, reward, next_state_id, terminated):
        # TODO: bellman optimality update (zero out future max Q if terminated is True)
        raise NotImplementedError

    def train(self, env, n_training_episodes=1000):
        # TODO: loop over episodes, decay epsilon, step MCEnv using info['state_id'], and update Qtable
        raise NotImplementedError


class ReplayBuffer:
    """ Fixed-size deque storing past (state, action, reward, next_state, terminated) transitions. """
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, terminated):
        # save one step transition so DQN can sample random mini-batches later
        self.buffer.append((state, int(action), float(reward), next_state, bool(terminated)))

    def sample(self, batch_size):
        # TODO: sample a random batch from self.buffer and stack into tensors
        raise NotImplementedError

    def __len__(self):
        return len(self.buffer)


class QNetwork(nn.Module):
    """ 3-layer MLP mapping the 34-float cave state vector to Q-values for all 6 actions. """
    def __init__(self, s_size=34, a_size=6, h_size=64):
        super().__init__()
        # 34 state inputs to 64 hidden to 64 hidden to 6 raw Q-values (no softmax at the end)
        self.fc1 = nn.Linear(s_size, h_size)
        self.fc2 = nn.Linear(h_size, h_size)
        self.fc3 = nn.Linear(h_size, a_size)

    def forward(self, x):
        # TODO: pass x through fc1 + relu, fc2 + relu, and fc3
        raise NotImplementedError


class DQN:
    """ Deep Q-Network agent using an online QNetwork, frozen target QNetwork, and ReplayBuffer. """
    def __init__(
        self,
        s_size=34,
        a_size=6,
        h_size=64,
        lr=1e-3,
        gamma=0.99,
        epsilon=0.1,
        batch_size=64,
        buffer_capacity=50000,
        target_update_freq=200,
        device="cpu",
    ):
        self.s_size = s_size
        self.a_size = a_size
        self.gamma = gamma
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.device = torch.device(device)

        # online network gets updated every step; target network gets copied every target_update_freq steps
        self.q_net = QNetwork(s_size, a_size, h_size).to(self.device)
        self.target_net = QNetwork(s_size, a_size, h_size).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)

    def act(self, observation, *, explore=False):
        # TODO: epsilon-greedy action selection using self.q_net (use eps=0 when explore=False)
        raise NotImplementedError

    def update(self):
        # TODO: sample batch from replay_buffer, compute TD target with target_net, and backprop loss
        raise NotImplementedError

    def train(self, env, n_episodes=1000):
        # TODO: run DQN episode loop, push transitions to replay_buffer, update q_net, and sync target_net
        raise NotImplementedError

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.q_net.state_dict(), path)

    def load(self, path):
        self.q_net.load_state_dict(torch.load(path, map_location=self.device))
        self.target_net.load_state_dict(self.q_net.state_dict())
