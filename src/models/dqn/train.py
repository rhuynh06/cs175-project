import numpy as np
import torch
import tqdm

from src.environment import MCEnv
from src.models.dqn import config
from src.models.dqn.agent import DQN
from src.utils.training_utils import cave_metadata, TrainingLog


def train(env, episodes=config.TRAIN_EPISODES, seed=config.SEED, log_path=None, device=None):
    if episodes < 1:
        raise ValueError("episodes must be positive")

    # setup DQN agent
    agent = DQN(s_size=env.obs_dim, a_size=int(env.action_space.n), h_size=config.HIDDEN_SIZE,
                lr=config.LR, gamma=config.GAMMA, batch_size=config.BATCH_SIZE,
                buffer_capacity=config.BUFFER_CAPACITY, learning_starts=config.LEARNING_STARTS,
                target_update_freq=config.TARGET_UPDATE_FREQ, device=device, seed=seed,
                metadata=cave_metadata(env))

    # setup training log
    log = TrainingLog(log_path, config.LOG_EVERY)

    try:
        for episode in tqdm.tqdm(range(episodes), desc="DQN training loop"):
            agent.epsilon = config.MIN_EPSILON + (config.MAX_EPSILON - config.MIN_EPSILON) * np.exp(-config.DECAY_RATE * episode)
            state, _ = env.reset(seed=seed + episode)
            total = 0.0
            losses = []
            while True:
                # get action
                action = agent.act(state, explore=True)

                # take step in environment
                next_state, reward, terminated, truncated, info = env.step(action)

                # store transition in replay buffer
                agent.remember(state, action, reward, next_state, terminated)

                # update Q-network using a batch of transitions
                loss = agent.update()

                # record loss for logging
                if loss is not None:
                    losses.append(loss)

                # update state and total reward
                total += reward
                state = next_state

                # end episode if terminated (lava/done) or truncated (max steps)
                if terminated or truncated:
                    break
                
            # record training log for this episode
            log.record(episode + 1, episodes, total, info, truncated, agent.epsilon,
                       float(np.mean(losses)) if losses else None)
    finally:
        log.close()
    return agent


def main():
    # modified for Colab support
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        # A small MLP is faster with one CPU thread than repeated thread scheduling.
        torch.set_num_threads(1)
    env = MCEnv(map_name=config.MAP_NAME, mode=config.MODE, max_steps=config.MAX_STEPS)
    try:
        agent = DQN(s_size=env.obs_dim, a_size=int(env.action_space.n), h_size=config.HIDDEN_SIZE,
                        lr=config.LR, gamma=config.GAMMA, batch_size=config.BATCH_SIZE,
                        buffer_capacity=config.BUFFER_CAPACITY, learning_starts=config.LEARNING_STARTS,
                        target_update_freq=config.TARGET_UPDATE_FREQ, device=device, seed=config.SEED,
                        metadata=cave_metadata(env))
        _ = agent.train(env, log_path=config.LOG_PATH)
        agent.save(config.MODEL_PATH)
        print(f"Saved DQN ({device}): {config.MODEL_PATH}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
