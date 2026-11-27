import json
from pathlib import Path
import numpy as np
import torch

# environment
from src.environment import MCEnv

# agents
from src.models.random_agent import RandomAgent
from src.models.q_learning.agent import QLearningAgent
from src.models.dqn.agent import DQN
from src.models.policy_gradient.agent import PG
from src.models.actor_critic.agent import A2C
from src.models.ppo.agent import PPOAgent

# config files
from src.models.q_learning import config
from src.models.dqn import config as dqn_config
from src.models.policy_gradient import config as pg_config
from src.models.actor_critic import config as a2c_config
from src.models.ppo import config as ppo_config

# training utils
from src.utils.training_utils import cave_metadata


class CraftGroundViewer:
    """ Display captured Minecraft RGB frames using OpenCV, without Pygame. """
    def __init__(self):
        import cv2
        self.cv2 = cv2
        self.window = "CraftGround evaluation (Q / Esc to close)"
        self.warned_black = False
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)

    def show(self, env, agent_name, episode, steps):
        frame = env.render()
        if frame is None:
            raise RuntimeError("CraftGround returned no camera frame")
        frame = np.asarray(frame)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected an RGB frame, got {frame.shape}")
        if not np.any(frame) and not self.warned_black:
            print("CraftGround supplied an all-black RGB frame. OpenCV cannot recover missing image data; "
                  "check Minecraft rendering/world loading if it persists.", flush=True)
            self.warned_black = True
        # CraftGround sends RGB; OpenCV displays BGR. Copy before drawing labels.
        display = self.cv2.cvtColor(frame, self.cv2.COLOR_RGB2BGR)
        label = f"{agent_name} | episode {episode} | step {steps}"
        self.cv2.putText(display, label, (10, 25), self.cv2.FONT_HERSHEY_SIMPLEX,
                         0.6, (255, 255, 255), 2)
        self.cv2.imshow(self.window, display)
        key = self.cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')) or self.cv2.getWindowProperty(self.window, self.cv2.WND_PROP_VISIBLE) < 1:
            raise KeyboardInterrupt

    def close(self):
        self.cv2.destroyAllWindows()

@torch.no_grad()
def evaluate_agent(env, select_action_fn, n_eval_episodes=20, seed=50, viewer=None, agent_name="Agent"):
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
        if viewer is not None:
            viewer.show(env, agent_name, ep + 1, steps)

        while not done:
            action = int(select_action_fn(obs, info))
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            steps += 1
            done = terminated or truncated
            if viewer is not None:
                viewer.show(env, agent_name, ep + 1, steps)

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


def main():
    env = MCEnv(map_name=config.MAP_NAME, mode=config.MODE, max_steps=config.MAX_STEPS)
    viewer = None
    try:
        metadata = cave_metadata(env)

        # Random Agent (baseline)
        agents = {"random": RandomAgent(int(env.action_space.n), seed=config.SEED)}

        q_path = config.MODEL_PATH
        dqn_path = dqn_config.MODEL_PATH.with_name(f"dqn_{config.MAP_NAME}.pt")
        pg_path = pg_config.MODEL_PATH
        a_path = a2c_config.ACTOR_WEIGHT_PATH
        c_path = a2c_config.CRITIC_WEIGHT_PATH
        ppo_path = ... # TODO

        # Q-Learning Agent
        if q_path.exists():
            agent = QLearningAgent(metadata, seed=config.SEED)
            agent.load(q_path)
            agents["q_learning"] = agent

        # DQN Agent
        if dqn_path.exists():
            agent = DQN(h_size=dqn_config.HIDDEN_SIZE, metadata=metadata, seed=config.SEED)
            agent.load(dqn_path)
            agents["dqn"] = agent

        # REINFORCE Agent
        if pg_path.exists():
            agent = PG(env=env) # defaults are set to values config
            agent.load(pg_path)
            agents["pg"] = agent

        # A2C Agent
        if a_path.exists() and c_path.exists():
            agent = A2C(env=env) # defaults are set to values config
            agent.load(a_path, c_path)
            agents["a2c"] = agent

        # PPO Agent # TODO!!!
        if ppo_path.exists():
            agent = PPOAgent(env=env) # defaults are set to values config
            agent.load(a_path, c_path)
            agents["a2c"] = agent

        # if craftground mode, setup OpenCV viewer
        if env.mode == "craftground":
            viewer = CraftGroundViewer()

        # evaluate each agent
        results = {}
        for name, agent in agents.items():
            results[name] = evaluate_agent(env, lambda obs, info: agent.act(obs),
                                           n_eval_episodes=config.EVAL_EPISODES, seed=config.SEED,
                                           viewer=viewer, agent_name=name)

        # print results
        print(json.dumps({"map": config.MAP_NAME, "results": results}, indent=2))

    except KeyboardInterrupt: # allow user to stop evaluation early (no partial results)
        print("Evaluation stopped; incomplete results are not reported.")
    finally:
        try:
            if viewer is not None:
                viewer.close()
        finally:
            env.close()


if __name__ == "__main__":
    main()
