import json
from pathlib import Path
import imageio
import numpy as np
from src.environment import MCEnv
from src.models.random_agent import RandomAgent
from src.models.q_learning.agent import QLearningAgent
from src.models.dqn.agent import DQN
from src.models.q_learning import config
from src.models.dqn import config as dqn_config
from src.models.training_utils import cave_metadata


def evaluate_agent(env, select_action_fn, n_eval_episodes=20, seed=50):
    """ Evaluate an agent on our 3D MCEnv cave maps and track proposal metrics. """
    episode_rewards = []
    episode_steps = []
    success_steps = []
    diamonds_collected = []
    successes = []
    lava_deaths = []
    timeouts = []

    for ep in range(n_eval_episodes):
        obs, info = env.reset(seed=seed + ep)
        total_reward = 0.0
        steps = 0
        done = False

        while not done:
            action = int(select_action_fn(obs, info))
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            steps += 1
            done = terminated or truncated

        is_success = bool(info["is_success"])
        episode_rewards.append(total_reward)
        episode_steps.append(steps)
        diamonds_collected.append(int(info["diamonds_collected"]))
        successes.append(int(is_success))
        lava_deaths.append(int(info["in_lava"]))
        timeouts.append(int(truncated and not is_success))
        if is_success:
            success_steps.append(steps)

    return {
        "n_episodes": n_eval_episodes,
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "success_rate": float(np.mean(successes)),
        "mean_diamonds": float(np.mean(diamonds_collected)),
        "lava_death_rate": float(np.mean(lava_deaths)),
        "timeout_rate": float(np.mean(timeouts)),
        "mean_steps": float(np.mean(episode_steps)),
        "mean_steps_success": float(np.mean(success_steps)) if success_steps else float("nan"),
    }


def record_video(env, select_action_fn, out_directory="./replay.mp4", fps=10, max_steps=200, seed=50):
    """ Save one rollout episode on MCEnv to an mp4 file (works for both fast_sim and craftground). """
    images = []
    obs, info = env.reset(seed=seed)
    frame = env.render()
    if frame is not None:
        images.append(frame)

    done = False
    steps = 0
    while not done and steps < max_steps:
        action = int(select_action_fn(obs, info))
        obs, _, terminated, truncated, info = env.step(action)
        frame = env.render()
        if frame is not None:
            images.append(frame)
        done = terminated or truncated
        steps += 1

    if images:
        Path(out_directory).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(out_directory, [np.asarray(img) for img in images], fps=fps)
    return len(images)


def main():
    env = MCEnv(map_name=config.MAP_NAME, mode=config.MODE, max_steps=config.MAX_STEPS)
    try:
        metadata = cave_metadata(env)
        agents = {"random": RandomAgent(int(env.action_space.n), seed=config.SEED)}
        q_path = config.MODEL_PATH
        dqn_path = dqn_config.MODEL_PATH.with_name(f"dqn_{config.MAP_NAME}.pt")
        if q_path.exists():
            agent = QLearningAgent(metadata, seed=config.SEED)
            agent.load(q_path)
            agents["q_learning"] = agent
        if dqn_path.exists():
            agent = DQN(h_size=dqn_config.HIDDEN_SIZE, metadata=metadata, seed=config.SEED)
            agent.load(dqn_path)
            agents["dqn"] = agent
        results = {}
        for name, agent in agents.items():
            results[name] = evaluate_agent(env, lambda obs, info: agent.act(obs),
                                           n_eval_episodes=config.EVAL_EPISODES, seed=config.SEED)
        print(json.dumps({"map": config.MAP_NAME, "results": results}, indent=2))
        print("Only available checkpoints are evaluated; each must match this cave.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
