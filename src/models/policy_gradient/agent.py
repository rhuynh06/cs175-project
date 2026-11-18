# Policy gradient model: REINFORCE
# Uses a 3-layer PyTorch MLP to predict action probabilities pi(a | s) over our 6 cave actions

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.distributions import Categorical

import config
from environment import MCEnv


class PolicyNetwork(nn.Module):
    """ 3-layer MLP mapping the 34-float cave state vector to softmax probabilities over 6 actions. """
    def __init__(self,
                 s_size : int=config.STATE_DIM,   # 34
                 a_size : int=config.ACTION_DIM,  # 6
                 h_size : int=config.HIDDEN_SIZE, # 64
                 device : str="cpu"): # "cpu" or "cuda:0", but we're all using macs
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
        pass x (state / observation vector) through fc1 + relu, fc2 + relu, fc3, then nn.softmax(x, dim=1)
        params
            x : state / observation vector, with 64 features / dims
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
        params
            state : numpy array of shape (s_size,), comes from MCEnv's reset() or step()
            deterministic : if True, picks the action with largest probability, otherwise picks action according to probabilities (default)
        returns
            action : action to take based on the given state / observation
            log_prob : log of the probability of that action
        """
        assert state.shape == (self.s_size,), f"state shape {state.shape} needs to be of shape ({self.s_size},)"

        # convert numpy state to (1, s_size) tensor
        state = torch.from_numpy(state).unsqueeze(0).to(self.device)
        # get action probabiltites
        action_probs = self.forward(state).cpu()

        # deterministic action
        if deterministic:
            return np.argmax(action_probs)

        # sample action using probability distribution
        m = Categorical(action_probs) # probability distribution
        action = m.sample()

        # return action, log probability of that action
        return action.item(), m.log_prob(action)

    def save(self, path : Path):
        """ Save parameters to an npz file. """
        # creating files if needed
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

        # save the weights
        np.savez(path,
                 *self.parameters(),
                 allow_pickle=False)

    def load(self, path : str | Path):
        """
        Load parameters from an npz file,
        Assumes current PolicyNetwork instance has the same amount of
        weights as what was saved (same s_size, h_size, a_size...)
        """
        # loading weights
        with np.load(path, allow_pickle=False) as data:
            for i, param in enumerate(self.parameters()):
                param.data = torch.nn.parameter.Parameter(torch.from_numpy(data[f"arr_{i}"]))




class PG:
    """ REINFORCE trainer wrapper updating PolicyNetwork at the end of each episode. """
    def __init__(self, s_size=34, a_size=6, h_size=64, lr=1e-3, gamma=0.99, device="cpu"):
        self.gamma = gamma
        self.device = torch.device(device)
        self.policy = PolicyNetwork(s_size=s_size, a_size=a_size, h_size=h_size, device=device).to(
            self.device
        )
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

    def act(self, observation, *, explore=False):
        # matches evaluate.py agent.act(obs) signature
        action, _ = self.policy.sample_action(observation, deterministic=not explore)
        return int(action)

    def train(self,
              policy : PolicyNetwork,
              optimizer : torch.optim.Optimizer,
              env : MCEnv,
              n_training_episodes : int=config.TRAIN_EPISODES,
              max_t : int=config.MAX_STEPS,
              print_every : int=100):
        """
        runs the REINFORCE algorithm.
        params
            policy : ...
            optimizer : ...
            env : the Minecraft environment
            n_training_episodes : number of epochs / episodes for training
            max_t : max steps per episode
            print_every : print results every this many steps
        returns
        """
        # implement REINFORCE discounted reward-to-go training loop
        for episode in range(n_training_episodes):
            state, info = env.reset()
            g = 0 # discounted reward-to-go

            # generate an episode (S,A,R...,S,A,R) following the given policy
            for step in range(max_t):
                action = policy.act(...)
                state, info = env.step(action)

                # calculate loss
                loss = ...

                # gradient descent
                optimizer.zero_grad()
                loss.backward()  # calculate gradient
                optimizer.step() # update weights

        raise NotImplementedError
