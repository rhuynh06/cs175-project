# Policy gradient model: REINFORCE
# Uses a 3-layer PyTorch MLP to predict action probabilities pi(a | s) over our 6 cave actions

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.distributions import Categorical
from collections import deque

from src.models.policy_gradient import config
from src.environment import MCEnv
from src.models.training_utils import TrainingLog


class PolicyNetwork(nn.Module):
    """ 3-layer MLP mapping the 34-float cave state vector to softmax probabilities over 6 actions. """
    def __init__(self,
                 s_size : int=config.STATE_DIM,   # 34
                 a_size : int=config.ACTION_DIM,  # 6
                 h_size : int=config.HIDDEN_SIZE, # 64
                 device : str="cpu") -> None:     # "cpu" or "cuda:0", but we're all using macs
        """
        params
            s_size : state dimension size
            a_size : action dimension size
            h_size : number of hidden units in the policy NN
            device : "cuda:0" or "cpu"
        """
        super().__init__()
        self.s_size = s_size
        self.a_size = a_size
        self.h_size = h_size
        self.device = torch.device(device)

        # 34 state inputs to 64 hidden to 64 hidden to 6 action logits
        self.fc1 = nn.Linear(s_size, h_size)
        self.fc2 = nn.Linear(h_size, h_size)
        self.fc3 = nn.Linear(h_size, a_size)

        # activation funcs
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        """
        Pass x through the policy network: fc1 -> relu -> fc2 -> relu -> fc3 -> softmax

        params
            x   : state / observation vector, with 64 features / dims
        returns
            out : tensor representing action probabilitites
        """
        assert x.shape[-1] == self.s_size, f"input dimension (shape is {x.shape}) needs to match state dimension, {self.s_size}"

        out = self.fc1(x)
        out = self.relu(out)

        out = self.fc2(out)
        out = self.relu(out)

        out = self.fc3(out)
        out = self.softmax(out)

        return out

    def act(self, state : np.ndarray, deterministic : bool=False) -> tuple[int, float]:
        """
        Returns the action to take based on the oberved state, and the log probability of that action.

        params
            state         : numpy array of shape (s_size,), comes from MCEnv's reset() or step()
            deterministic : if True, picks the action with largest probability, otherwise picks action according to probabilities (default)
        returns
            action        : action to take based on the given state / observation
            log_prob      : log of the probability of that action
        """
        assert state.shape == (self.s_size,), f"state shape {state.shape} needs to be of shape ({self.s_size},)"

        # convert numpy state to (1, s_size) tensor
        state = torch.from_numpy(state).unsqueeze(0).to(self.device)
        # get action probabiltites
        action_probs = self.forward(state).cpu()

        # deterministic action
        if deterministic:
            return np.argmax(action_probs), 0

        # sample action using probability distribution
        m = Categorical(action_probs) # probability distribution
        action = m.sample()

        # return action, log probability of that action
        return action.item(), m.log_prob(action)

    @torch.no_grad()
    def save(self, path : Path) -> None:
        """
        Save parameters to an npz file.

        params
            path : path to the npz file you want to save the model parameters to
        """
        # creating files if needed
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

        # save the weights
        np.savez(path,
                 *self.parameters(),
                 allow_pickle=False)

    @torch.no_grad()
    def load(self, path : str | Path) -> None:
        """
        Load parameters from an npz file.
        Assumes current PolicyNetwork instance has the same amount of
        weights as what was saved (same s_size, h_size, a_size...)

        params
            path : path to the npz file you want to load the model parameters from
        """
        # loading weights
        with np.load(path, allow_pickle=False) as data:
            for i, param in enumerate(self.parameters()):
                param.data = torch.nn.parameter.Parameter(torch.from_numpy(data[f"arr_{i}"]))




class PG:
    """ REINFORCE trainer wrapper updating PolicyNetwork at the end of each episode. """
    def __init__(self,
                 s_size : int=config.STATE_DIM,
                 a_size : int=config.ACTION_DIM,
                 h_size : int=config.HIDDEN_SIZE,
                 lr     : float=config.LR,
                 gamma  : float=config.GAMMA,
                 device : str="cpu") -> None:
        """
        params
            s_size : state dimension size
            a_size : action dimension size
            h_size : number of hidden units in the policy NN
            lr     : learning rate for optimizer
            gamma  : discount factor for rewards
            device : "cuda:0" or "cpu"
        """
        self.gamma = gamma
        self.device = torch.device(device)

        self.policy = PolicyNetwork(s_size=s_size, a_size=a_size, h_size=h_size, device=device).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr) # use Adam optimizer

    def act(self,
            observation : np.ndarray, *,
            explore : bool=False) -> int:
        """
        Outputs optimal policy given an observed state.

        params
            observation : observed state, numpy array of shape (s_size,), comes from MCEnv's reset() or step()
            explore     : if true, does stochastic policy, otherwise does deterministic policy (default)
        returns
            action      : the action to take
        """
        action, _ = self.policy.act(observation, deterministic=not explore)
        return action

    def train(self,
              env : MCEnv,
              n_training_episodes : int=config.TRAIN_EPISODES,
              max_t : int=config.MAX_STEPS,
              log_path : Path=config.LOG_PATH) -> list[float]:
        """
        Runs the REINFORCE algorithm.

        params
            env                 : the Minecraft environment
            n_training_episodes : number of epochs / episodes for training
            max_t               : max steps per episode
            log_path            : filepath where to store the training log
        returns
            scores              : list of total reward per episode
        """
        log = TrainingLog(log_path, config.LOG_EVERY)
        scores = []

        # implement REINFORCE discounted reward-to-go training loop
        for episode in range(n_training_episodes):
            saved_log_probs = []
            rewards = []
            state, info = env.reset()

            # generate an episode (S,A,R...,S,A,R) following the given policy
            for step in range(max_t):
                action, log_prob = self.policy.act(state)
                saved_log_probs.append(log_prob)
                state, reward, terminated, truncated, info = env.step(action)
                rewards.append(reward)

                if terminated or truncated:
                    break

            scores.append(sum(rewards))

            # calculate the discounted returns at each timestep
            returns = deque(maxlen=max_t) # deque instead of list to reduce the time complexity
            n_steps = len(rewards)

            for t in range(n_steps)[::-1]:
                disc_return_t = (returns[0] if len(returns)>0 else 0)
                returns.appendleft(rewards[t] + self.gamma * disc_return_t) # sum of the gamma-discounted return at time t (G_t) + the reward at time t

            # standardization for training stability
            eps = np.finfo(np.float32).eps.item() # machine epsilon

            # eps is added to the standard deviation of the returns to avoid numerical instabilities
            returns = torch.tensor(returns)
            returns = (returns - returns.mean()) / (returns.std(unbiased=False) + eps) # standard deviation >= 0

            # calculate loss
            policy_loss = []
            for log_prob, disc_return in zip(saved_log_probs, returns):
                policy_loss.append(-log_prob * disc_return)
            policy_loss = torch.cat(policy_loss).sum()

            # gradient descent to optimize our policy
            self.optimizer.zero_grad()
            policy_loss.backward()  # calculate gradient
            self.optimizer.step() # update weights

            # print results
            log.record(episode + 1, n_training_episodes, scores[-1], info, truncated, epsilon=np.NaN)

        log.close()
        return scores

    @torch.no_grad()
    def save(self, path : Path) -> None:
        """
        Wrapper that saves policy NN parameters to an npz file.

        params
            path : path to the npz file you want to save the model parameters to
        """
        self.policy.save(path)

    @torch.no_grad()
    def load(self, path : str | Path) -> None:
        """
        Wrapper that loads policy NN parameters from an npz file.
        Assumes current PolicyNetwork instance has the same amount of
        weights as what was saved (same s_size, h_size, a_size...)

        params
            path : path to the npz file you want to load the model parameters from
        """
        self.policy.load(path)
