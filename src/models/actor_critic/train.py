import numpy as np
import torch
from pathlib import Path
from torch.distributions import Categorical

from src.models.actor_critic import config

from src.models.actor_critic.agent import A2C, _display
from src.environment import MCEnv
from src.evaluate import CraftGroundViewer
from stable_baselines3 import A2C as sb_A2C


def train(a2c : A2C,
        env : MCEnv,
        n_episodes : int=config.TRAIN_EPISODES,
        log_interval : int=config.LOG_EVERY,
        log_path : Path=None) -> list[int]:
    """
    Wrapper to train the A2C agent

    params
        x : the minecraft environment, or an existing A2C model
        n_episodes : how many episodes to use for training
        log_interval : how often to log
        log_path : path where to store the training log
    returns
        scores : list of each episode's total reward
    """
    # train
    scores = a2c.train(env, n_episodes, log_interval, log_path)
    return scores


@torch.no_grad()
def test(a2c        : A2C,
        env         : MCEnv,
        n_episodes  : int=config.EVAL_EPISODES,
        max_steps   : int=config.MAX_STEPS,
        explore     : bool=True) -> int:
    """
    Tests the agent, displays progress using CraftGroundViewer

    params
        n_episodes  : how many episodes to test over
        max_steps : max steps per episode
        explore   : if True, follow stochastic policy, otherwise deterministic
    returns
        total_reward : total reward over all episodes
    """
    success = 0
    fail = 0
    total_reward = 0

    viewer = CraftGroundViewer()
    viewer.show(env, "A2C", 0, 0)

    # go through episodes
    for episode in range(n_episodes):
        state, _ = env.reset()
        for step in range(max_steps):
            # choose action
            action = a2c.act(state, explore=explore)
            # print(action)

            # step
            next_state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            state = next_state

            # print debug info
            if config.DISPLAY:
                success, fail = _display(reward, success, fail)

            # visualize
            viewer.show(env, "A2C", episode, step)

            # stop
            if terminated or truncated:
                break

    viewer.close()

    return total_reward


def test_baseline(env           : MCEnv,
                  n_episodes    : int=config.EVAL_EPISODES,
                  num_steps     : int=config.MAX_STEPS):
    """ Helper function to test and visualize A2C from stablebaseline3. """
    # train
    sb = sb_A2C("MlpPolicy", env)
    sb.learn(num_steps)
    print("training done")

    # test
    success = 0
    viewer = CraftGroundViewer()
    viewer.show(env, "a2c", "test", 0)

    for episode in range(n_episodes):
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
        env = MCEnv(map_name=config.MAP_NAME, mode=config.MODE, max_steps=config.MAX_STEPS)
        a2c = A2C(seed=config.SEED)

        # load weights
        # a2c.load(config.ACTOR_WEIGHT_PATH, config.CRITIC_WEIGHT_PATH) # comment out if training from scratch

        # train
        scores = train(a2c, env, n_episodes=config.TRAIN_EPISODES, log_path=config.LOG_PATH)

        # save weights
        a2c.save(config.ACTOR_WEIGHT_PATH, config.CRITIC_WEIGHT_PATH)
        print(f"Saved Actor  network weights to: {config.ACTOR_WEIGHT_PATH}")
        print(f"Saved Critic network weights to: {config.CRITIC_WEIGHT_PATH}")


        # # test (deterministic)
        # total_reward = test(a2c, env, n_episodes=1, explore=False)
        # print("total reward for deterministic test episode:", total_reward)

        # # test (stochastic)
        # N = 50
        # total_reward = test(a2c, env, n_episodes=N, explore=True)
        # print(f"total reward for {N} stochastic test episode:", total_reward)


        # # compare with stablebaselines3
        # test_baseline(env)

    finally:
        env.close()

if __name__ == "__main__":
    main()
