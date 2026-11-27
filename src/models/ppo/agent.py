# Proximal Policy Optimization (PPO-Clip) starter template
# Uses a shared MLP trunk with an actor head pi(a | s) and critic head V(s), plus an SB3 baseline helper

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from pathlib import Path
from collections import deque
from math import ceil
import tqdm

from src.environment import MCEnv
from src.models.actor_critic.agent import A2C
from src.models.ppo import config
from src.utils.training_utils import TrainingLog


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

    def forward(self, x : torch.Tensor):
        """
        Forward pass of actor-critic network.

        params
            x : input matrix of shape (batch, 34)
        returns
            action_probs : action probabilities of shape (batch, 6)
            state_value  : V(s), estimated expected future return from this state, of shape (batch, 1)
        """
        # shared_fc1 + relu, shared_fc2 + relu, then return (F.softmax(actor_head(x), dim=-1), critic_head(x))
        out = self.shared_fc1(x)
        out = self.relu(out)

        out = self.shared_fc2(out)
        out = self.relu(out)

        action_probs = self.softmax(self.actor_head(out))
        state_value = self.critic_head(out)

        return action_probs, state_value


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
        device          : str="cpu"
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
            device          : "cuda:0" or "cpu"
        """
        # unlike REINFORCE (1 update per episode, can jump too far on noisy returns), PPO saves old_log_prob
        # during rollout and clips the policy ratio pi_new / pi_old to [1 - clip_eps, 1 + clip_eps]
        # so we can do multiple gradient epochs per batch without destabilizing the policy
        self.s_size = s_size
        self.a_size = a_size

        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.clip_eps = clip_eps
        self.batch_size = batch_size
        self.rollout_size = rollout_size

        self.device = torch.device(device)

        self.net = ActorCriticNetwork(s_size=s_size, a_size=a_size, h_size=h_size).to(self.device)
        self.actor_optimizer = optim.Adam(self.net.parameters(), lr=lr)

    def act(self, observation, *, explore=False):
        # convert (34,) observation to a (1, 34) float tensor, run self.net,
        observation = torch.from_numpy(observation).unsqueeze(0).to(self.device)

        # sample from Categorical(probs) if explore=True, or take argmax(probs) if explore=False
        raise NotImplementedError

    def train(self,
            env           : MCEnv,
            n_episodes    : int=config.TRAIN_EPISODES,
            log_interval  : int=config.LOG_EVERY,
            log_path      : Path=None,
            disp          : bool=True) -> list[int]:
        """
        Training loop for PPO

        params
            env             : the minecraft environment
            n_episodes      : number of epochs / episodes for training
            log_interval    : log after this many steps
            log_path        : filepath where to store the training log
            disp            : if True, prints training log
        returns
            scores          : list of total reward per episode
        """
        # collect rollouts, compute returns R_t and advantages A_t = R_t - V(s_t),
        # then optimize the clipped actor objective + critic MSE loss - entropy bonus

        log = TrainingLog(path=log_path, every=log_interval, disp=disp)
        scores = []

        # variables for log
        batch_a_loss = 0
        batch_c_loss = 0

        # progress bar
        episode_bar = tqdm.tqdm(range(n_episodes), desc="PPO training loop")
        episode = next(episode_bar)

        # training loop
        while episode < n_episodes:
            state, info = env.reset()
            state = torch.from_numpy(state)
            episode_reward = 0.0

            states  = [state] # s_t
            actions = []
            rewards = []
            old_log_probs = []
            value_estimates = [] # V(s_t)
            entropies = []

            # collect rollout
            for _ in range(self.rollout_size):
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
                value_estimates.append(state_value)
                entropies.append(m.entropy())

                # finish episode during rollout
                if done:
                    # record episode's total reward
                    scores.append(episode_reward)

                    # record into log
                    log.record(
                        episode=episode + 1,
                        episodes=n_episodes,
                        reward=episode_reward,
                        info=info,
                        truncated=truncated,
                        epsilon=self.clip_eps, # fixed at 0.2 rn
                        loss={"batch actor loss" : batch_a_loss, "batch critic loss" : batch_c_loss}
                    )

                    # maintenance
                    episode = next(episode_bar) # StopIteration error when done
                    episode_reward = 0.0

                    # reset environment
                    state, info = env.reset()
                    state = torch.from_numpy(state)

                states.append(state)   # s_t+1

            # compute discounted returns at each timestep
            n_steps = len(rewards)
            returns = deque(maxlen=n_steps) # R_t

            for t in range(n_steps)[::-1]:
                disc_reward = returns[0] if len(returns)>0 else 0
                returns.appendleft(rewards[t] + self.gamma * disc_reward)

            # standardize for training stability
            eps = np.finfo(states[0].dtype).eps.item() # machine epsilon
            returns = torch.tensor(returns)
            returns = (returns - returns.mean()) / (returns.std(unbiased=False) + eps) # standard deviation is >= 0

            # compute advantages
            # A_t = R_t - V(s_t)
            advantages = returns - value_estimates

            batch_a_loss = 0
            batch_c_loss = 0

            # do updates / optimization
            for batch in range(ceil(n_steps / self.batch_size)):
                # get current policy
                states = torch.Tensor(states).reshape(-1, self.s_size)
                action_probs, state_value = self.net(states)
                m = Categorical(action_probs)
                log_probs = m.log_prob(actions)

                # ratio = current_policy / old_policy == e^(log_current_policy - log_old_policy)
                ratios = torch.exp(log_probs - old_log_probs)

                # actor loss is the clipped surrogate objective
                unclipped = ratios * advantages
                clipped = torch.clip(ratios, min=1-self.clip_eps, max=1+self.clip_eps) * advantages
                actor_loss = torch.min(unclipped, clipped) - self.entropy_coef * np.array(entropies)

                # critic loss is MSE
                start = batch * self.batch_size
                critic_loss = torch.mean(torch.square(state_value - returns[start:min(start+self.batch_size,n_steps)]))

                # record loss
                batch_a_loss += actor_loss.detach().item()
                batch_c_loss += critic_loss.detach().item()

                # gradient descent (actor)
                self.actor_optim.zero_grad()
                actor_loss.backward(retrain_graph=True) # shared actor and critic network
                self.actor_optim.step()

                # gradient descent (critic)
                self.critic_optim.zero_grad()
                critic_loss.backward()
                self.critic_optim.step()

        # close training log
        log.close()
        episode_bar.close()

        # return total reward for each episode
        return scores

    @torch.no_grad()
    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), path)

    @torch.no_grad()
    def load(self, path):
        self.net.load_state_dict(torch.load(path, map_location=self.device))

    @staticmethod
    def build_sb3_baseline(env, **kwargs):
        # Import only when used: SB3 loads OpenCV, which conflicts with Pygame's SDL.
        from stable_baselines3 import PPO as SB3_PPO

        # helper to train/compare Stable-Baselines3 MlpPolicy PPO directly on MCEnv
        return SB3_PPO("MlpPolicy", env, verbose=1, **kwargs)
