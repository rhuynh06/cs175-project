import json
import numpy as np
import torch
from torch.distributions import Categorical
from pathlib import Path
import tqdm # progress bar

from src.environment import MCEnv
from src.utils.training_utils import TrainingLog, cave_metadata, seed_training
from src.models.actor_critic import config


class A2C(torch.nn.Module):
    def __init__(self, 
                 s_size         : int = config.STATE_DIM,  # 34
                 a_size         : int = config.ACTION_DIM,  # 6
                 h_size         : int = config.HIDDEN_SIZE, # 128
                 device         : str = "cpu",
                 actor_lr       : float = config.ACTOR_LR,
                 critic_lr      : float = config.CRITIC_LR,
                 entropy_coef   : float = config.ENTROPY_COEF,
                 gamma          : float = config.GAMMA,
                 seed           : int = config.SEED):
        """
        parameters
            s_size      : observation (state) space, dim of state vector from env
            a_size      : action space, how many possible actions are available
            h_size      : number of neurons per hidden layer (4 for now)
            device      : device to run on
            actor_lr    : actor nn learning rate
            critic_lr   : critic nn learning rate
            gamma       : discount factor for discounted rewards
        """

        super().__init__()

        self.device = torch.device(device)
        self.entropy_coef = entropy_coef
        self.seed = seed
        seed_training(seed)  # Seed before initializing network weights.
        self.metadata = None  # Filled from the actual training environment.
        self.gamma = gamma

        # policy (action | state)
        self.actor = torch.nn.Sequential(
            torch.nn.Linear(s_size, h_size),
            torch.nn.ReLU(),
            torch.nn.Linear(h_size, h_size),
            torch.nn.ReLU(),
            torch.nn.Linear(h_size, h_size),
            torch.nn.ReLU(),
            torch.nn.Linear(h_size, a_size),
            torch.nn.Softmax(dim=-1) # output probabilities
        ).to(self.device)

        # V (state)
        self.critic = torch.nn.Sequential(
            torch.nn.Linear(s_size, h_size),
            torch.nn.ReLU(),
            torch.nn.Linear(h_size, h_size),
            torch.nn.ReLU(),
            torch.nn.Linear(h_size, h_size),
            torch.nn.ReLU(),
            torch.nn.Linear(h_size, h_size),
            torch.nn.ReLU(),
            torch.nn.Linear(h_size, 1) # output a number
        ).to(self.device)

        # optimizers
        self.actor_optim  = torch.optim.RMSprop(self.actor.parameters(),  lr=actor_lr)
        self.critic_optim = torch.optim.RMSprop(self.critic.parameters(), lr=critic_lr)
    
    def forward(self, observation : np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of actor and critic models

        params
            observation : observed state from MCEnv environment
        returns
            action_prob : action probabilities of shape (a_size,)
            state_value : scalar value of being in the observed state
        """
        x = torch.from_numpy(observation).to(self.device)
        action_prob  = self.actor(x)
        state_value = self.critic(x)
        return action_prob, state_value

    def act(self, observation, *, explore=False):
        """ Return action based on observation. """
        probs, val = self.forward(observation)
        if explore: # stochastic
            m = Categorical(probs)
            action = m.sample()
        else: # deterministic
            action = np.argmax(probs)
        return action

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
        # Restart random streams so other notebook cells do not change this run.
        seed_training(self.seed)
        env.action_space.seed(self.seed)
        self.metadata = cave_metadata(env)
        self.metadata["training_seed"] = self.seed
        log = TrainingLog(path=log_path, every=log_interval, disp=disp)
        success = 0
        fail = 0

        scores = []

        # training loop
        for episode in tqdm.tqdm(range(n_episodes), desc="A2C training loop"):
            state, info = env.reset(seed=self.seed if episode == 0 else None)
            state = torch.from_numpy(state)
            done = False
            episode_reward = 0.0

            # run through an episode
            while not done:
                # actor estimates policy()
                action_probs = self.actor(state)
                m = Categorical(action_probs)
                action = m.sample()
    
                # environment step
                next_state, reward, terminated, truncated, info = env.step(action)
                next_state = torch.from_numpy(next_state)
                done = terminated or truncated

                # print debug info
                if config.DISPLAY:
                    success, fail = _display(reward, success, fail)
    
                # critic estimates value(state) function
                state_value = self.critic(state) # V(s)
    
                # advantage calculation
                with torch.no_grad():
                    if done:
                        # Q(s,a) = R + gamma * 0 (bc terminal state)
                        value = reward
                    else:
                        # Q(s,a) = R + gamma * V(s')
                        value = reward + self.gamma * self.critic(next_state)
                # A(s,a) = Q(s,a) - V(s)
                advantage = value - state_value
    
                # entropy to encourage exploration
                entropy = m.entropy()
    
                # actor loss
                actor_loss = - m.log_prob(action) * advantage.detach() - self.entropy_coef * entropy
    
                # critic loss
                critic_loss = torch.square(advantage)
    
                # gradient descent (actor)
                self.actor_optim.zero_grad()
                actor_loss.backward()
                self.actor_optim.step()
    
                # gradient descent (critic)
                self.critic_optim.zero_grad()
                critic_loss.backward()
                self.critic_optim.step()
    
                # transition steps
                state = next_state
                episode_reward += reward

            # display results
            if config.DISPLAY and episode % 10 == 0:
                print(f"episode {episode}/{n_episodes}, \t reward = {episode_reward}")

            # record total reward for this episode
            scores.append(episode_reward)

            # record info
            log.record(episode=episode + 1,
                       episodes=n_episodes,
                       reward=episode_reward,
                       info=info,
                       truncated=truncated,
                       epsilon=np.nan,
                       loss={"actor loss" : actor_loss.detach().item(), "critic loss" : critic_loss.detach().item()})

        # close training log
        log.close()

        # return total reward for each episode
        return scores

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
                 metadata=json.dumps(self.metadata))
        np.savez(critic_weight_path,
                 *self.critic.parameters(),
                 metadata=json.dumps(self.metadata))

    @torch.no_grad()
    def load(self, actor_weight_path : str | Path, critic_weight_path : str | Path):
        """
        Load Actor and Critic parameters from npz files,
        Assumes current a2c instance has the same amount of
        weights as what was saved
        """
        # Both halves must describe the same training environment; old files use None.
        with np.load(actor_weight_path, allow_pickle=False) as actor_data, np.load(critic_weight_path, allow_pickle=False) as critic_data:
            actor_metadata = json.loads(str(actor_data["metadata"])) if "metadata" in actor_data else None
            critic_metadata = json.loads(str(critic_data["metadata"])) if "metadata" in critic_data else None
        if actor_metadata != critic_metadata:
            raise ValueError("A2C actor and critic training metadata do not match")
        self.metadata = actor_metadata

        # loading actor weights
        with np.load(actor_weight_path, allow_pickle=False) as data:
            for i, param in enumerate(self.actor.parameters()):
                param.data = torch.nn.parameter.Parameter(torch.from_numpy(data[f"arr_{i}"]))

        # loading critic weights
        with np.load(critic_weight_path, allow_pickle=False) as data:
            for i, param in enumerate(self.critic.parameters()):
                param.data = torch.nn.parameter.Parameter(torch.from_numpy(data[f"arr_{i}"]))

def _display(reward : int, success : int, fail : int) -> tuple[int,int]:
        """
        Helper function to print debug info for our A2C class

        params
            reward  : the reward obtained from the environment
            success : the total number of successful runs so far
            fail    : the total number of failed runs so far
        returns
            success : updated number of successful runs
            fail    : updated number of failed runs
        """
        if reward > 0:
            success += 1
            print("SUCCESS", success) # mined diamond (reward=100)
        elif reward < -1:
            fail += 1
            print("...fail", fail) # fell in lava (reward=-100)
        return success, fail
