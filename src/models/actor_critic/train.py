import numpy as np
import torch
from pathlib import Path
from torch.distributions import Categorical

from src.models.actor_critic import config

from src.models.actor_critic.agent import A2C
from src.environment import MCEnv


def train(policy : A2C,
          env : MCEnv,
          actor_optimizer : torch.optim.Optimizer,
          critic_optimizer : torch.optim.Optimizer,
          episodes : int=config.TRAIN_EPISODES,
          gamma : float=0.99,
          log_path : Path=None) -> None:
    """
    params
        env : the minecraft environment
        actor_optimizer : optimizer for actor NN
        critic_optimizer : optimizer for critic NN
        episodes : how many episodes to use for training
        gamma : discount factor in advantage function
        log_path : path where to store the training log
    """
    
    for episode in range(episodes):
        state, info = env.reset()
        state = torch.from_numpy(state)
        done = False
        episode_reward = 0

        while not done:
            # actor estimates policy()
            action_probs = policy.actor(state)
            m = Categorical(action_probs)
            action = m.sample()

            # environment step
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state = torch.from_numpy(next_state)
            done = terminated or truncated

            # critic estimates value(state) function
            state_value = policy.critic(state)           # V(s)
            next_state_value = policy.critic(next_state) # V(s')

            # advantage calculation
            if done:
                # Q(s,a) = R + gamma * 0 (bc terminal state)
                value = reward
            else:
                # Q(s,a) = R + gamma * V(s')
                value = reward + gamma * next_state_value
            # A(s,a) = Q(s,a) - V(s)
            advantage = value - state_value

            # actor loss
            actor_loss = - m.log_prob(action) * advantage.detach()
            # - torch.log(action_probs[action]) * advantage.detach()

            # critic loss
            critic_loss = torch.square(advantage)

            # gradient descent (actor)
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            # gradient descent (critic)
            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

            state = next_state
            episode_reward += reward

        if episode % 10 == 0:
            print(f"episode {episode}/{episodes}, \t reward = {episode_reward}")


@torch.no_grad()
def test(policy : A2C,
         env : MCEnv,) -> int:
    state, _ = env.reset()
    done = False
    total_reward = 0

    while not done:
        action = policy.act(state)
        # action = np.argmax(action_probs)

        next_state, reward, terminated, truncated, _ = env.step(action)

        done = terminated or truncated

        total_reward += reward
        state = next_state

    return total_reward


def main():
    try:
        a2c = A2C()
        env = MCEnv()
        actor_optimizer = torch.optim.Adam(a2c.actor.parameters())
        critic_optimizer = torch.optim.Adam(a2c.critic.parameters())

        train(a2c, env, actor_optimizer, critic_optimizer)
        a2c.save(config.ACTOR_WEIGHT_PATH, config.CRITIC_WEIGHT_PATH)

        total_reward = test(a2c, env)

        print("total reward for test episode:", total_reward)

    finally:
        env.close()

if __name__ == "__main__":
    main()

    # a = A2C()

    # a.save(config.ACTOR_WEIGHT_PATH, config.CRITIC_WEIGHT_PATH)
    # gen = a.actor.parameters()
    # print(next(gen))

    # a.load(config.ACTOR_WEIGHT_PATH, config.CRITIC_WEIGHT_PATH)
    # gen = a.actor.parameters()
    # print(next(gen))
