import numpy as np
import torch
from pathlib import Path

from src.models.actor_critic import config

from src.models.actor_critic.agent import A2C
from src.environment import MCEnv


def train(policy : A2C,
          env : MCEnv,
          actor_optimizer : torch.optim.Optimizer,
          critic_optimizer : torch.optim.Optimizer,
          episodes : int=config.TRAIN_EPISODES,
          log_path : Path=None) -> None:
    
    for episode in range(episodes):
        state, info = env.reset()
        done = False
        episode_reward = 0

        while not done:
            # actor selects action
            action_probs = policy.actor(state)
            action = np.random.choice(config.ACTION_DIM, p=action_probs)

            # environment step
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # critic estimates advantage function
            state_adv = policy.critic(state)[0,0]
            next_state_adv = policy.critic(next_state)[0,0]

            # # advantage
            # if done:
            #     value = reward
            # else:
            #     value = reward + gamma * next_state_value
            # advantage = value - state_value


            # actor loss
            actor_loss = - np.log(action_probs[0, action] + 1e-8) * state_adv

            # critic loss
            critic_loss = np.square(state_adv)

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
            print(f"episode {episode}/{episodes}, reward={episode_reward}")

def test(policy : A2C,
         env : MCEnv,) -> int:
    state, _ = env.reset()
    done = False
    total_reward = 0

    while not done:
        action_probs = policy.act(state)
        action = np.argmax(action_probs[0])

        next_state, reward, terminated, truncated, _ = env.step(action)

        done = terminated or truncated

        total_reward += reward
        state = next_state

    return total_reward

def main():
    try:
        a2c = A2C(...)
        env = MCEnv(...)
        actor_optimizer = ...
        critic_optimizer = ...

        train(a2c, env, actor_optimizer, critic_optimizer)
        # config.MODEL_PATH.parent.mkdir(exist_ok=True)
        a2c.save(config.WEIGHT_PATH)

        total_reward = test(a2c, env)

        print("total reward for test episode:", total_reward)

    finally:
        env.close()

if __name__ == "__main__":
    # main()

    a = A2C()

    a.save(config.ACTOR_WEIGHT_PATH, config.CRITIC_WEIGHT_PATH)
    # gen = a.actor.parameters()
    # print(next(gen))

    a.load(config.ACTOR_WEIGHT_PATH, config.CRITIC_WEIGHT_PATH)
    # gen = a.actor.parameters()
    # print(next(gen))
