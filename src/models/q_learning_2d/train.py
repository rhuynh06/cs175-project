import csv
from contextlib import nullcontext
import numpy as np
import tqdm

from src.models.q_learning_2d import config
from src.mvp_environment import BaseEnv
from src.models.q_learning_2d.agent import QLearningAgent


def train(env, episodes=config.TRAIN_EPISODES, seed=config.SEED, log_path=None):
    """ Train the agent """
    if episodes < 1 or config.LOG_EVERY < 1:
        raise ValueError("episodes and LOG_EVERY must be positive")
    agent = QLearningAgent(int(env.action_space.n), seed=seed)
    recent = []
    fields = ["episode", "map_seed", "epsilon", "reward", "steps", "success", "died", "timeout"]

    # create log file
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    with (log_path.open("w", newline="") if log_path is not None else nullcontext()) as log_file:
        # create CSV writer
        writer = csv.DictWriter(log_file, fieldnames=fields) if log_file is not None else None

        # write header row (uses fields above)
        if writer is not None:
            writer.writeheader()

        for episode in tqdm.tqdm(range(episodes), desc="Q-Learning (2D) training loop"):
            # reduce epsilon/exploration over time
            agent.epsilon = config.MIN_EPSILON + (config.MAX_EPSILON - config.MIN_EPSILON) * np.exp(
                -config.DECAY_RATE * episode
            )

            # loop thru training maps (want to actually learn and see results)
            map_seed = config.TRAIN_MAP_SEEDS[episode % len(config.TRAIN_MAP_SEEDS)]
            state, _ = env.reset(seed=map_seed)

            # run one episode: act, observe, update until terminated or truncated
            total_reward = 0.0
            while True:
                # choose action
                action = agent.act(state, explore=True)

                # step in environment
                next_state, reward, terminated, truncated, info = env.step(action)

                # update Q-table with observed transition
                agent.update(state, action, reward, next_state, terminated, truncated)

                # update state and total reward
                total_reward += reward
                state = next_state

                # end episode if terminated (lava/done) or truncated (max steps)
                if terminated or truncated:
                    break

            # record results of this episode
            result = {
                "episode": episode + 1,
                "map_seed": map_seed,
                "epsilon": agent.epsilon,
                "reward": total_reward,
                "steps": info["steps"],
                "success": int(info["success"]),
                "died": int(info["died"]),
                "timeout": int(truncated),
            }
            recent.append(result)

            # log results to file
            if writer is not None:
                writer.writerow(result)
                log_file.flush()

            # print average results of this interval (if LOG_EVERY or last episode)
            if (episode + 1) % config.LOG_EVERY == 0 or episode + 1 == episodes:
                success_rate = np.mean([r["success"] for r in recent])
                mean_reward = np.mean([r["reward"] for r in recent])
                mean_steps = np.mean([r["steps"] for r in recent])
                print(
                    f"Episodes {recent[0]['episode']}-{episode + 1}/{episodes} | "
                    f"success {success_rate:.0%} | reward {mean_reward:.2f} | "
                    f"steps {mean_steps:.1f} | epsilon {agent.epsilon:.3f}",
                    flush=True,
                )
                recent.clear()

    return agent

def main():
    """ Train Q-learning, then save its table for evaluation. """
    env = BaseEnv(size=config.GRID_SIZE, max_steps=config.MAX_STEPS)
    try:
        agent = train(env, log_path=config.LOG_PATH)
        config.MODEL_PATH.parent.mkdir(exist_ok=True)
        agent.save(config.MODEL_PATH)
        print(f"Trained for {config.TRAIN_EPISODES} episodes. Saved {config.MODEL_PATH}")
        print(f"Training log: {config.LOG_PATH}")
        print("Next: python -m src.evaluate_2d")
    finally:
        env.close()

if __name__ == "__main__":
    main()
