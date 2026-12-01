import json
# Proximal Policy Optimization (PPO-Clip) starter template
# Uses a shared MLP trunk with an actor head pi(a | s) and critic head V(s), plus an SB3 baseline helper

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from pathlib import Path
from collections import deque
from typing import Any
import tqdm

from src.environment import MCEnv
from src.models.ppo import config
from src.utils.training_utils import TrainingLog, cave_metadata, seed_training


class ActorCriticNetwork(nn.Module):
    """ Shared-trunk MLP outputting action probabilities pi(a | s) and state value V(s). """
    def __init__(self,
                 s_size : int=config.STATE_DIM,
                 a_size : int=config.ACTION_DIM,
                 h_size : int=config.HIDDEN_SIZE):
        super().__init__()
        # input x has shape (batch, 34): 3 norm (x,y,z) + 2 sin/cos yaw + 27 nearby 3x3x3 blocks + 2 diamond ratios.
        # expand 34 inputs into 64 hidden units to learn local cave patterns, then pass through a second 64-unit layer
        self.shared_fc1 = nn.Linear(s_size, h_size) # (batch, 34) to (batch, 64)
        self.shared_fc2 = nn.Linear(h_size, h_size) # (batch, 64) to (batch, 64)

        # split the 64-dim features into two heads (no ReLU here since logits and V(s) can be negative, e.g. -100 near lava):
        # actor_head: (batch, 6) raw logits (softmaxed in forward() into probabilities over the 6 actions)
        # critic_head: (batch, 1) scalar state value V(s) estimating expected future return from this state
        self.actor_head = nn.Linear(h_size, a_size)
        self.critic_head = nn.Linear(h_size, 1)

        # activation functions
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x : torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of actor-critic network.

        params
            x : input matrix of shape (batch, 34) or (34,)
        returns
            action_probs : action probabilities of shape (batch, 6) or (6,)
            state_value  : V(s), estimated expected future return from this state, of shape (batch, 1) or (1,)
        """
        # shared_fc1 + relu, shared_fc2 + relu, then return (F.softmax(actor_head(x), dim=-1), critic_head(x))
        out = self.shared_fc1(x)
        out = self.relu(out)

        out = self.shared_fc2(out)
        out = self.relu(out)

        action_probs = self.softmax(self.actor_head(out))
        state_value = self.critic_head(out)

        return action_probs, state_value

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
        np.savez(path, *self.parameters(), metadata=json.dumps(metadata))

    @torch.no_grad()
    def load(self, path : str | Path) -> None:
        """
        Load parameters from an npz file, assumes same shape of network.

        params
            path : path to the npz file you want to load the model parameters from
        """
        # loading weights
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"])) if "metadata" in data else None
            for i, param in enumerate(self.parameters()):
                param.data = torch.nn.parameter.Parameter(torch.from_numpy(data[f"arr_{i}"]))
        return metadata


class PPOAgent:
    """ PPO agent with clipped surrogate objective (plus Stable-Baselines3 helper). """
    def __init__(
        self,
        s_size          : int=config.STATE_DIM,
        a_size          : int=config.ACTION_DIM,
        h_size          : int=config.HIDDEN_SIZE,
        lr              : float=config.LR,
        gamma           : float=config.GAMMA,
        entropy_coef    : float=config.ENTROPY_COEF,
        clip_eps        : float=config.CLIP_EPS,
        batch_size      : int=config.BATCH_SIZE,
        rollout_size    : int=config.ROLLOUT_SIZE,
        epochs          : int=config.EPOCHS,
        device          : str="cpu",
        seed            : int=config.SEED
    ):
        """
        params
            s_size          : state dimension size
            a_size          : action dimension size
            h_size          : number of hidden units in the policy NN
            lr              : learning rate for optimizer
            gamma           : discount factor for rewards
            entropy_coef    : entropy coefficient
            clip_eps        : clip range, controls how much the new policy can deviate from the old one
            batch_size      : number of samples processed together in a gradient update
            rollout_size    : number of environment steps collected in each rollout
            epochs          : number of epochs to update network
            device          : "cuda:0" or "cpu"
        """
        # unlike REINFORCE (1 update per episode, can jump too far on noisy returns), PPO saves old_log_prob
        # during rollout and clips the policy ratio pi_new / pi_old to [1 - clip_eps, 1 + clip_eps]
        # so we can do multiple gradient epochs per batch without destabilizing the policy
        self.s_size = s_size
        self.a_size = a_size

        self.seed = seed
        seed_training(seed)  # Seed before initializing network weights.
        self.metadata = None  # Filled from the actual training environment.
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.clip_eps = clip_eps
        self.batch_size = batch_size
        self.rollout_size = rollout_size
        self.epochs = epochs

        self.device = torch.device(device)

        self.net = ActorCriticNetwork(s_size=s_size, a_size=a_size, h_size=h_size).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr)

    def act(self, observation : np.ndarray | torch.Tensor, *, explore : bool=False) -> torch.Tensor:
        """
        Returns an action based on the currently observed state.

        params
            observation : state vector of shape (34,)
            explore     : if True, samples with respect to action probabilities, otherwise pick action with the greatest probability
        returns
            a 1d tensor representing the action of shape (1,)
        """
        # convert to tensor
        if type(observation) == np.ndarray:
            observation = torch.from_numpy(observation).to(self.device)

        # pass through actor critic network
        action_probs, _ = self.net(observation)

        # deterministic policy
        if not explore:
            return torch.argmax(action_probs)

        # stochastic policy
        m = Categorical(action_probs)
        return m.sample()

    @torch.no_grad()
    def rollout(self,
                start_state     : torch.Tensor,
                env             : MCEnv,
                episode         : int,
                n_episodes      : int,
                episode_reward  : float) -> tuple[
                    list[torch.Tensor], # states
                    list[torch.Tensor], # actions
                    list[float],        # rewards
                    list[torch.Tensor], # old_log_probs
                    list[torch.Tensor], # value_estimates
                    dict[int, dict[str, Any]], # rollout_info
                    float]:             # episode_reward
        """
        Rollout phase for PPO, updates trajectory (states, actions, rewards, old_log_probs, value_estimates).

        params
            start_state     : the starting state to start the rollout from of shape (s_size=34,)
            env             : the minecraft environment used in train()
            episode         : the current episode number (0-indexed)
            n_episodes      : the total number of episodes to train on
            episode_reward  : the episode reward to continue from (can start rollout from the middle of an episode this way)
        returns
            states           : list of states for the rollout
            actions          : list of actions for the rollout
            rewards          : list of rewards for the rollout
            old_log_probs    : list of 0d tensors
            value_estimates  : list of 0d tensors
            rollout_info     : dictionary where keys are the rollout step number where an episode ends, values are a dictionary containing relevant log info
            episode_reward   : running cumulative reward for the current episode
        """
        states = [start_state]
        actions = []
        rewards = []
        old_log_probs = []
        value_estimates = []
        rollout_info = {}

        state = start_state

        for step in range(self.rollout_size):
            # pass through actor-critic network
            action_probs, state_value = self.net(state)
            m = Categorical(action_probs)
            action = m.sample()

            # environment step
            state, reward, terminated, truncated, info = env.step(action)
            state = torch.from_numpy(state)
            episode_reward += reward
            done = terminated or truncated

            # record trajectory
            actions.append(action) # a_t
            rewards.append(reward) # r_t+1
            old_log_probs.append(m.log_prob(action))
            value_estimates.append(state_value.squeeze(0))

            # finish episode during rollout
            if done:
                episode += 1
                # record info for logging
                info_dict = {
                    "episode"   : episode,          # rollout step number
                    "reward"    : episode_reward,   # episode reward
                    "info"      : info,             # info dict from end of episode
                    "truncated" : truncated         # if an episode was truncated or not
                }
                rollout_info[step] = info_dict
    
                episode_reward = 0.0
                
                # reset environment
                state, info = env.reset()
                state = torch.from_numpy(state)

            # no more than n_episodes
            if episode >= n_episodes:
                return states, actions, rewards, old_log_probs, value_estimates, rollout_info, episode_reward

            states.append(state)   # s_t+1

        return states, actions, rewards, old_log_probs, value_estimates, rollout_info, episode_reward

    @torch.no_grad()
    def calc_returns(self, rewards : list[float]) -> torch.Tensor:
        """
        Calculates and returns the discounted rewards / rewards-to-go.

        params
            rewards : list of rewards for each timestep of the rollout
        returns
            returns : the discounted rewards for each timestep of the rollout
        """
        n_steps = len(rewards)
        returns = deque(maxlen=n_steps) # R_t (also writen as G_t)

        # return_t = immediate reward + return_t+1
        for t in range(n_steps)[::-1]:
            disc_reward = returns[0] if len(returns)>0 else 0
            returns.appendleft(rewards[t] + self.gamma * disc_reward)

        # standardize for training stability
        eps = torch.finfo(float).eps # machine epsilon
        returns = torch.tensor(returns)
        returns = (returns - returns.mean()) / (returns.std(unbiased=False) + eps) # standard deviation is >= 0

        return returns

    def update(self,
            n_steps         : int,
            states          : torch.Tensor,
            actions         : torch.Tensor,
            old_log_probs   : torch.Tensor,
            returns         : torch.Tensor,
            advantages      : torch.Tensor) -> torch.Tensor:
        """
        Goes through the rollout trajectory (an epoch) to update the model in batches.

        params
            n_steps         : number of steps in the rollout
            states          : all the states collected from the rollout
            actions         : all the actions collected from the rollout
            old_log_probs   : the log of the probabilities collected from the rollout
            returns         : discounted cumulative return calculated from the rollout's rewards
            advantages      : the advantage value at each timestep of the rollout
        returns
            loss            : the sum of actor and critic network loss, used for logging
        """
        for start_step in range(0, n_steps, self.batch_size):
            end_step = start_step + self.batch_size

            # get current policy
            action_probs, state_value = self.net(states[start_step : end_step]) # (batch,6), (batch,1)
            m = Categorical(action_probs)
            log_probs = m.log_prob(actions[start_step : end_step])

            # ratio = current_policy / old_policy == e^(log_current_policy - log_old_policy)
            ratios = torch.exp(log_probs - old_log_probs[start_step : end_step]) # (batch,)

            # actor loss is the clipped surrogate objective
            unclipped = ratios * advantages[start_step : end_step]
            clipped = torch.clip(ratios, min=1-self.clip_eps, max=1+self.clip_eps) * advantages[start_step : end_step]
            actor_loss = - torch.mean(torch.minimum(unclipped, clipped)) - self.entropy_coef * torch.mean(m.entropy())

            # critic loss is MSE
            state_value = state_value.squeeze(1) # (batch,1) to (batch,)
            critic_loss = torch.nn.MSELoss()(state_value, returns[start_step : end_step])

            # record loss
            loss = actor_loss + critic_loss

            # gradient descent
            self.optimizer.zero_grad()
            loss.backward() # shared actor and critic networks
            self.optimizer.step()

        return loss.detach()
    
    def train(self,
            env           : MCEnv,
            n_episodes    : int=config.TRAIN_EPISODES,
            log_interval  : int=config.LOG_EVERY,
            log_path      : Path=None,
            disp          : bool=True) -> list[int]:
        """
        Training loop for PPO.

        params
            env             : the minecraft environment
            n_episodes      : number of episodes for training
            log_interval    : log after this many steps
            log_path        : filepath where to store the training log
            disp            : if True, prints training log
        returns
            scores          : list of total reward per episode
        """
        # collect rollouts, compute returns R_t and advantages A_t = R_t - V(s_t),
        # then optimize the clipped actor objective + critic MSE loss - entropy bonus

        # Restart random streams so other notebook cells do not change this run.
        seed_training(self.seed)
        env.action_space.seed(self.seed)
        self.metadata = cave_metadata(env)
        self.metadata["training_seed"] = self.seed
        log = TrainingLog(path=log_path, every=log_interval, disp=disp)
        scores = []

        state, info = env.reset(seed=self.seed)
        state = torch.from_numpy(state)
        episode_reward = 0.0

        # progress bar
        episode_bar = iter(tqdm.tqdm(range(n_episodes), desc="PPO training loop"))
        episode = next(episode_bar)

        # training loop
        while episode < n_episodes:
            # collect rollout
            with torch.no_grad():
                states, actions, rewards, old_log_probs, value_estimates, rollout_info, episode_reward = self.rollout(state, env, episode, n_episodes, episode_reward)

                # save starting state for next time / start next rollout from where we left last time
                if len(states) > self.rollout_size:
                    state = states[-1]
                else:
                    # reset
                    state, info = env.reset()
                    state = torch.from_numpy(state)


                # compute discounted returns at each timestep
                returns = self.calc_returns(rewards)


                # convert lists of tensors to tensor for batch updates
                states = torch.stack(states[:self.rollout_size]) # shape (rollout_size=128, state_dim=34)
                actions = torch.stack(actions)
                # rewards = torch.tensor(rewards)
                old_log_probs = torch.stack(old_log_probs)
                value_estimates = torch.stack(value_estimates)


                # compute advantages
                # A_t = R_t - V(s_t)
                advantages = returns - value_estimates
                # normalize advantage
                eps = torch.finfo(advantages.dtype).eps
                advantages = (advantages - advantages.mean()) / (advantages.std() + eps)

            # batch updates
            n_steps = len(rewards)
            for _ in range(self.epochs):
                loss = self.update(n_steps, states, actions, old_log_probs, returns, advantages)

            # record episode's total reward
            with torch.no_grad():
                for finish_step, success_info in rollout_info.items():
                    scores.append(success_info["reward"])

                    # record into log
                    log.record(
                        episode   = success_info["episode"],
                        episodes  = n_episodes,
                        reward    = success_info["reward"],
                        info      = success_info["info"],
                        truncated = success_info["truncated"],
                        epsilon   = self.clip_eps, # fixed at 0.2 rn
                        loss      = loss
                    )

                    # progress bar update
                    try:
                        episode = next(episode_bar) # StopIteration error when done
                    except StopIteration:
                        episode = n_episodes

        # close training log
        log.close()
        episode_bar.close()

        # return total reward for each episode
        return scores

    @torch.no_grad()
    def save(self, path : Path) -> None:
        """
        Wrapper that saves actor-critic network parameters to an npz file.

        params
            path : path to the npz file you want to save the model parameters to
        """
        self.net.save(path, metadata=self.metadata)

    @torch.no_grad()
    def load(self, path : str | Path) -> None:
        """
        Wrapper that loads actor-critic network parameters from an npz file,
        assumes instance has the same shape as what's loaded.

        params
            path : path to the npz file you want to load the model parameters from
        """
        self.metadata = self.net.load(path)

    @staticmethod
    def build_sb3_baseline(env, **kwargs):
        """ Returns an instance of SB3's version of PPO to compare as a baseline. """
        # Import only when used: SB3 loads OpenCV, which conflicts with Pygame's SDL.
        from stable_baselines3 import PPO as SB3_PPO

        # helper to train/compare Stable-Baselines3 MlpPolicy PPO directly on MCEnv
        return SB3_PPO("MlpPolicy", env, verbose=1, **kwargs)
