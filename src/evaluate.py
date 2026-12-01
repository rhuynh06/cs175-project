"""Evaluate saved 3D agents on all caves; reusable metrics and viewer helpers."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.environment import MCEnv
from src.models import A2C, DQN, PG, PPOAgent, QLearningAgent, RandomAgent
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



OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
MAPS = ("easy_cave", "medium_cave", "hard_cave")
CHECKPOINTS = {
    "Q-learning": ("q_learning_easy_cave.npz",),
    "DQN": ("dqn_easy_cave.pt",),
    "REINFORCE": ("reinforce.npz",),
    "A2C": ("actor.npz", "critic.npz"),
    "PPO": ("ppo.npz",),
}


def load_agents(output_dir=OUTPUT_DIR, seed=50):
    """Load available models; skip a model if any required weight file is missing."""
    output_dir = Path(output_dir)
    agents = {"Random": RandomAgent(6, seed=seed)}
    training_maps = {"Random": None}
    for name, filenames in CHECKPOINTS.items():
        missing = [filename for filename in filenames if not (output_dir / filename).is_file()]
        if missing:
            print(f"Skipping {name}: missing {', '.join(missing)}")
            continue
        path = output_dir / filenames[0]
        if name == "Q-learning":
            with np.load(path, allow_pickle=False) as data:
                metadata = json.loads(str(data["metadata"]))
            agent = QLearningAgent(metadata, seed=seed)
        elif name == "DQN":
            data = torch.load(path, map_location="cpu", weights_only=True)
            state_size, action_size, hidden_size = data["architecture"]
            agent = DQN(s_size=state_size, a_size=action_size, h_size=hidden_size,
                        metadata=data["metadata"], seed=seed)
        else:
            with np.load(path, allow_pickle=False) as weights:
                hidden_size = weights["arr_0"].shape[0]
            agent = {"REINFORCE": PG, "A2C": A2C, "PPO": PPOAgent}[name](h_size=hidden_size)
        if name == "A2C":
            agent.load(path, output_dir / "critic.npz")
        else:
            agent.load(path)
        agents[name] = agent
        training_maps[name] = (agent.metadata or {}).get("map")
    return agents, training_maps


def q_policy_for_cave(trained_agent, env, seed):
    # Decode target observations using target dimensions and diamond counts.
    # Reuse learned absolute-state keys; unseen keys get zero values (random ties).
    policy = QLearningAgent(cave_metadata(env), seed=seed)
    policy.q = trained_agent.q
    return policy


def run_suite(output_dir=OUTPUT_DIR, n_episodes=50, seed=50, max_steps=100):
    """Evaluate available agents on each cave, with settings and source hashes."""
    if n_episodes < 1 or max_steps < 1:
        raise ValueError("Episode count and step limit must be positive")
    output_dir = Path(output_dir)
    torch.set_num_threads(1)
    agents, training_maps = load_agents(output_dir, seed)
    rows = []
    for map_name in MAPS:
        env = MCEnv(map_name=map_name, mode="fast_sim", max_steps=max_steps)
        try:
            for name, trained in agents.items():
                torch.manual_seed(seed)
                if name == "Q-learning":
                    agent = q_policy_for_cave(trained, env, seed)
                    evaluation_kind = "same map" if training_maps[name] == map_name else "transfer"
                else:
                    agent = trained
                    evaluation_kind = ("baseline" if name == "Random" else
                                       "training map unknown" if training_maps[name] is None else
                                       "same map" if training_maps[name] == map_name else "transfer")
                if hasattr(agent, "rng"):
                    agent.rng = np.random.default_rng(seed)
                metrics = evaluate_agent(env, lambda obs, info: agent.act(obs),
                                         n_eval_episodes=n_episodes, seed=seed)
                # Strict JSON uses null, rather than NaN, when no episode succeeds.
                metrics = {k: None if isinstance(v, float) and not np.isfinite(v) else v
                           for k, v in metrics.items()}
                rows.append({"map": map_name, "agent": name,
                             "training_map": training_maps[name],
                             "evaluation_kind": evaluation_kind, **metrics})
        finally:
            env.close()
    return {
        "settings": {"mode": "fast_sim", "episodes_per_pair": n_episodes,
                     "seed": seed, "max_steps": max_steps, "explore": False,
                     "rng_reset_per_pair": True},
        "checkpoint_sha256": {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
                              for agent_name in agents if agent_name in CHECKPOINTS
                              for name in CHECKPOINTS[agent_name]},
        "notes": ["Fixed caves: reset seeds do not create new layouts.",
                  "Legacy checkpoints without metadata have an unknown training map.",
                  "Q-learning uses target-cave state decoding with the unchanged saved Q-table.",
                  "This evaluates existing checkpoints; it does not train map-specific models."],
        "results": rows,
    }


def save_results(report, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation_all_caves.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (output_dir / "evaluation_all_caves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report["results"][0]))
        writer.writeheader()
        writer.writerows(report["results"])


def main():
    report = run_suite()
    save_results(report)
    for row in report["results"]:
        print(f"{row['map']:12} {row['agent']:10} | success {row['success_rate']:.0%} "
              f"| return {row['mean_reward']:.2f} | steps {row['mean_steps']:.1f}")
    print(f"Saved evaluation_all_caves.json and .csv to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
