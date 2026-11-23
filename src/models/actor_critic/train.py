import numpy as np
import torch
from pathlib import Path
from torch.distributions import Categorical

from src.models.actor_critic import config

from src.models.actor_critic.agent import A2C
from src.environment import MCEnv
from src.evaluate import CraftGroundViewer
from stable_baselines3 import A2C as sb_A2C


def train(policy : A2C,
          episodes : int=config.TRAIN_EPISODES,
          log_interval : int=config.LOG_EVERY,
          log_path : Path=None) -> None:
    """
    params
        episodes : how many episodes to use for training
        log_interval : how often to log
        log_path : path where to store the training log
    """
    policy.train(episodes, log_interval, log_path)


@torch.no_grad()
def test(policy : A2C,
         env : MCEnv,) -> int:
    total_reward = 0

    viewer = CraftGroundViewer()
    viewer.show(env, "A2C", "Test", 0)

    # go though 1 test episode
    for episode in range(config.EVAL_EPISODES):
        state, _ = env.reset()
        for step in range(config.MAX_STEPS):
            # choose action
            action = policy.act(state, explore=True)
            # print(action)

            # step
            next_state, reward, terminated, truncated, _ = env.step(action)

            total_reward += reward
            state = next_state

            # visualize
            viewer.show(env, "A2C", episode, step)

            # stop
            if terminated or truncated:
                break

    viewer.close()

    return total_reward


def test_baseline(env : MCEnv,
                  num_episodes : int=config.EVAL_EPISODES,
                  num_steps : int=config.MAX_STEPS):
    """ Test and visualize A2C from stablebaseline3. """
    # train
    sb = sb_A2C("MlpPolicy", env)
    sb.learn(num_steps)
    print("training done")

    # test
    success = 0
    viewer = CraftGroundViewer()
    viewer.show(env, "a2c", "test", 0)

    for episode in range(num_episodes):
        total = 0
        state, _ = env.reset()
        for step in range(num_steps):
            action, _ = sb.predict(state)
            state, reward, terminated, truncated, _ = env.step(action)
            total += reward
            if reward > 1:
                success += 1
                print("success", success)
            viewer.show(env, "a2c", episode, step)
            # print(total)
            if terminated or truncated:
                break


def main():
    try:
        # initialize
        a2c = A2C()
        env = MCEnv(max_steps=config.MAX_STEPS)
        actor_optimizer = torch.optim.Adam(a2c.actor.parameters())
        critic_optimizer = torch.optim.Adam(a2c.critic.parameters())

        # load weights
        # a2c.load(config.ACTOR_WEIGHT_PATH, config.CRITIC_WEIGHT_PATH) # comment out if training from scratch

        # train
        train(a2c, env, actor_optimizer, critic_optimizer, episodes=1000)

        # save weights
        a2c.save(config.ACTOR_WEIGHT_PATH, config.CRITIC_WEIGHT_PATH)

        # test
        total_reward = test(a2c, env)
        print("total reward for test episode:", total_reward)


        # compare with stablebaselines3
        # test_baseline(env)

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
