import numpy as np
import torch
from torch.distributions import Categorical
from pathlib import Path

from src.models.actor_critic import config


class A2C(torch.nn.Module):
    def __init__(self, 
                 state_dim  : int = config.STATE_DIM,   # 34
                 action_dim : int = config.ACTION_DIM,  # 6
                 h_size : int = 128):
        """
        parameters
            state_dim   : observation (state) space
            h_size      : number of neurons per hidden layer (4 for now)
        """

        super().__init__()

        # policy (action | state)
        self.actor = torch.nn.Sequential(
            torch.nn.Linear(state_dim, h_size),
            torch.nn.ReLU(),
            torch.nn.Linear(h_size, h_size),
            torch.nn.ReLU(),
            torch.nn.Linear(h_size, h_size),
            torch.nn.ReLU(),
            torch.nn.Linear(h_size, action_dim),
            torch.nn.ReLU(),
            torch.nn.Softmax() # output probabilities
        )

        # advantage (state, action) == Q (state, action) - V (state, action)
        self.critic = torch.nn.Sequential(
            torch.nn.Linear(state_dim, h_size),
            torch.nn.ReLU(),
            torch.nn.Linear(h_size, h_size),
            torch.nn.ReLU(),
            torch.nn.Linear(h_size, h_size),
            torch.nn.ReLU(),
            torch.nn.Linear(h_size, h_size),
            torch.nn.ReLU(),
            torch.nn.Linear(h_size, 1) # output a number
        )

    @torch.no_grad()
    def forward(self, observation : np.ndarray):
        """ Forward pass of A2C model; returns action probability matrix. """
        return self.actor(observation)

    @torch.no_grad()
    def act(self, observation, *, explore=False):
        """ Return action based on observation. """
        probs = self.forward(observation)
        if explore: # stochastic
            m = Categorical(probs)
            action = m.sample()
        else: # deterministic
            action = np.argmax(probs)
        return action

    @torch.no_grad()
    def save(self, actor_weight_path : Path, critic_weight_path : Path):
        """ Save Actor and Critic parameters to an npz file. """
        # creating files if needed
        actor_weight_path.parent.mkdir(parents=True, exist_ok=True)
        actor_weight_path.touch()
        critic_weight_path.parent.mkdir(parents=True, exist_ok=True)
        critic_weight_path.touch()

        # save the weights
        np.savez(actor_weight_path,
                 *self.actor.parameters(),
                 allow_pickle=False)
        np.savez(critic_weight_path,
                 *self.critic.parameters(),
                 allow_pickle=False)

    @torch.no_grad()
    def load(self, actor_weight_path : str | Path, critic_weight_path : str | Path):
        """
        Load Actor and Critic parameters from an npz file,
        Assumes current a2c instance has the same amount of
        weights as what was saved
        """
        # loading actor weights
        with np.load(actor_weight_path, allow_pickle=False) as data:
            for i, param in enumerate(self.actor.parameters()):
                param.data = torch.nn.parameter.Parameter(torch.from_numpy(data[f"arr_{i}"]))

        # loading critic weights
        with np.load(critic_weight_path, allow_pickle=False) as data:
            for i, param in enumerate(self.critic.parameters()):
                param.data = torch.nn.parameter.Parameter(torch.from_numpy(data[f"arr_{i}"]))
