import numpy as np
import tqdm

from src.environment import MCEnv
from src.models.q_learning import config
from src.models.q_learning.agent import QLearningAgent
from src.utils.training_utils import cave_metadata, TrainingLog


def train(env, episodes=config.TRAIN_EPISODES, seed=config.SEED, log_path=None):
    if episodes < 1:
        raise ValueError("episodes must be positive")

    # setup Q-learning agent (3D)
    agent = QLearningAgent(cave_metadata(env), alpha=config.ALPHA, gamma=config.GAMMA, seed=seed)

    # setup training log
    log = TrainingLog(log_path, config.LOG_EVERY)
    
    try:
        for episode in tqdm.tqdm(range(episodes), desc="Q-Learning training loop"):
            agent.epsilon = config.MIN_EPSILON + (config.MAX_EPSILON - config.MIN_EPSILON) * np.exp(-config.DECAY_RATE * episode)
            state, _ = env.reset(seed=seed + episode)
            total = 0.0
            while True:
                # choose action
                action = agent.act(state, explore=True)

                # step in environment
                next_state, reward, terminated, truncated, info = env.step(action)

                # update Q-table with observed transition
                agent.update(state, action, reward, next_state, terminated, truncated)

                # update state and total reward
                total += reward
                state = next_state

                # end episode if terminated (lava/done) or truncated (max steps)
                if terminated or truncated:
                    break

            # record training log for this episode
            log.record(episode + 1, episodes, total, info, truncated, agent.epsilon)
    finally:
        log.close()
    return agent


def main():
    env = MCEnv(map_name=config.MAP_NAME, mode=config.MODE, max_steps=config.MAX_STEPS)
    try:
        agent = QLearningAgent(cave_metadata(env), alpha=config.ALPHA, gamma=config.GAMMA, seed=config.SEED)
        _ = agent.train(env, log_path=config.LOG_PATH)
        agent.save(config.MODEL_PATH)
        print(f"Saved Q-table: {config.MODEL_PATH}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
