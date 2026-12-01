import json
# Policy gradient model: REINFORCE
# Uses a 3-layer PyTorch MLP to predict action probabilities pi(a | s) over our 6 cave actions

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.distributions import Categorical
from collections import deque
import tqdm

from src.environment import MCEnv
from src.models.policy_gradient import config
from src.utils.training_utils import TrainingLog, cave_metadata, seed_training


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

        # 34 state inputs to 128 hidden to 128 hidden to 6 action logits
        self.fc1 = nn.Linear(s_size, h_size)
        self.fc2 = nn.Linear(h_size, h_size)
        self.fc3 = nn.Linear(h_size, a_size)

        # activation funcs
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=0)

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        """
        Pass x through the policy network: fc1 -> relu -> fc2 -> relu -> fc3 -> softmax

        params
            x   : state / observation vector, with 34 features (s_size,)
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
            entropy       : entropy of picking action
        """
        assert state.shape == (self.s_size,), f"state shape {state.shape} needs to be of shape ({self.s_size},)"

        # convert numpy state to (s_size,) tensor
        state = torch.from_numpy(state).to(self.device)
        # get action probabiltites
        action_probs = self.forward(state).cpu()

        # deterministic action
        if deterministic:
            return np.argmax(action_probs), 0, 0

        # sample action using probability distribution
        m = Categorical(action_probs) # probability distribution
        action = m.sample()

        # return action, log probability of that action
        return action.item(), m.log_prob(action), m.entropy()

    @torch.no_grad()
    def save(self, path : Path, metadata=None) -> None:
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
                 metadata=json.dumps(metadata))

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
            metadata = json.loads(str(data["metadata"])) if "metadata" in data else None
            for i, param in enumerate(self.parameters()):
                param.data = torch.nn.parameter.Parameter(torch.from_numpy(data[f"arr_{i}"]))
        return metadata


class PG:
    """ REINFORCE trainer wrapper updating PolicyNetwork at the end of each episode. """
    def __init__(self,
                 s_size         : int=config.STATE_DIM,
                 a_size         : int=config.ACTION_DIM,
                 h_size         : int=config.HIDDEN_SIZE,
                 lr             : float=config.LR,
                 gamma          : float=config.GAMMA,
                 entropy_coef   : float=config.ENTROPY_COEF,
                 device         : str="cpu",
                 seed           : int=config.SEED) -> None:
        """
        params
            s_size          : state dimension size
            a_size          : action dimension size
            h_size          : number of hidden units in the policy NN
            lr              : learning rate for optimizer
            gamma           : discount factor for rewards
            entropy_coef    : entropy coefficient
            device          : "cuda:0" or "cpu"
        """
        self.seed = seed
        seed_training(seed)  # Seed before initializing network weights.
        self.metadata = None  # Filled from the actual training environment.
        self.gamma = gamma
        self.entropy_coef = entropy_coef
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
        action, _, _ = self.policy.act(observation, deterministic=not explore)
        return action

    def train(self,
              env           : MCEnv,
              n_episodes    : int=config.TRAIN_EPISODES,
              log_interval  : int=config.LOG_EVERY,
              log_path      : Path=None,
              disp          : bool=True) -> list[int]:
        """
        Runs the REINFORCE algorithm.

        params
            env             : the minecraft environment
            n_episodes      : number of epochs / episodes for training
            log_interval    : log after this many steps
            log_path        : filepath where to store the training log
            disp            : if True, prints training log
        returns
            scores          : list of total reward per episode
        """
        # Restart random streams so other notebook cells do not change this run.
        seed_training(self.seed)
        env.action_space.seed(self.seed)
        self.metadata = cave_metadata(env)
        self.metadata["training_seed"] = self.seed
        log = TrainingLog(path=log_path, every=log_interval, disp=disp)
        scores = []

        # implement REINFORCE discounted reward-to-go training loop
        for episode in tqdm.tqdm(range(n_episodes), desc="REINFORCE training loop"):
            saved_log_probs = []
            saved_entropies = []
            rewards = []
            state, info = env.reset(seed=self.seed if episode == 0 else None)
            done = False

            # generate an episode (S,A,R...,S,A,R) following the given policy
            while not done:
                action, log_prob, entropy = self.policy.act(state)
                saved_log_probs.append(log_prob)
                saved_entropies.append(entropy)
                state, reward, terminated, truncated, info = env.step(action)
                rewards.append(reward)
                done = terminated or truncated
            scores.append(sum(rewards))

            # calculate the discounted returns at each timestep
            returns = deque(maxlen=env.max_steps) # deque instead of list to reduce the time complexity
            n_steps = len(rewards)

            for t in range(n_steps)[::-1]:
                disc_return_t = (returns[0] if len(returns)>0 else 0)
                returns.appendleft(rewards[t] + self.gamma * disc_return_t) # sum of the gamma-discounted return at time t (G_t) + the reward at time t

            # standardization for training stability
            eps = np.finfo(state.dtype).eps.item() # machine epsilon

            # eps is added to the standard deviation of the returns to avoid numerical instabilities
            returns = torch.tensor(returns)
            returns = (returns - returns.mean()) / (returns.std(unbiased=False) + eps) # standard deviation is >= 0

            # calculate loss
            policy_loss = []
            for log_prob, disc_return, entropy in zip(saved_log_probs, returns, saved_entropies):
                policy_loss.append(-log_prob * disc_return - self.entropy_coef * entropy)
            policy_loss = torch.stack(policy_loss).sum()

            # gradient descent to optimize our policy
            self.optimizer.zero_grad()
            policy_loss.backward() # calculate gradient
            self.optimizer.step()  # update weights

            # record results
            log.record(episode+1, n_episodes, scores[-1], info, truncated, epsilon=np.nan)

        # close the training log
        log.close()

        return scores

    @torch.no_grad()
    def save(self, path : Path) -> None:
        """
        Wrapper that saves policy NN parameters to an npz file.

        params
            path : path to the npz file you want to save the model parameters to
        """
        self.policy.save(path, metadata=self.metadata)

    @torch.no_grad()
    def load(self, path : str | Path) -> None:
        """
        Wrapper that loads policy NN parameters from an npz file.
        Assumes current PolicyNetwork instance has the same amount of
        weights as what was saved (same s_size, h_size, a_size...)

        params
            path : path to the npz file you want to load the model parameters from
        """
        self.metadata = self.policy.load(path)
