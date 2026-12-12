"""Evaluate saved 3D agents on all caves; reusable metrics and viewer helpers."""
import csv
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from src.environment import MCEnv
from src.models import A2C, DQN, PG, PPOAgent, QLearningAgent, RandomAgent
from src.utils.training_utils import cave_metadata


class FastSimViewer:
    """Show the simulator's top-down RGB grid in Pygame at a watchable speed."""
    def __init__(self):
        import pygame
        self.pygame = pygame
        pygame.display.init()
        self.window = None
        self.clock = pygame.time.Clock()

    def show(self, env, agent_name, episode, steps):
        pygame = self.pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key in (pygame.K_q, pygame.K_ESCAPE)
            ):
                raise KeyboardInterrupt
        frame = np.asarray(env.render(), dtype=np.uint8)
        surface = pygame.surfarray.make_surface(frame.transpose(1, 0, 2))
        size = (surface.get_width() * 2, surface.get_height() * 2)
        if self.window is None or self.window.get_size() != size:
            self.window = pygame.display.set_mode(size)
        pygame.display.set_caption(
            f"Fast simulator | {env.cave_map.name} | {agent_name} | "
            f"episode {episode} | step {steps} | Q / Esc to close"
        )
        self.window.blit(pygame.transform.scale(surface, size), (0, 0))
        pygame.display.flip()
        self.clock.tick(env.metadata.get("render_fps", 10))

    def close(self):
        self.pygame.display.quit()
        self.window = None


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


def record_video(env, select_action_fn, out_directory="./replay.mp4", fps=10, max_steps=200, seed=50):
    """ Save one rollout episode on MCEnv to an mp4 file (works for both fast_sim and craftground). """
    import imageio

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
        step_frames = info.get("frames") if isinstance(info, dict) else None
        if step_frames:
            images.extend(step_frames)
        else:
            frame = env.render()
            if frame is not None:
                images.append(frame)
        done = terminated or truncated
        steps += 1

    if images:
        Path(out_directory).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(out_directory, [np.asarray(img) for img in images], fps=fps)
    return len(images)


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
MAPS = ("easy_cave", "medium_cave", "hard_cave")
CHECKPOINTS = {
    "Q-learning": ("q_learning_easy_cave.npz",),
    "DQN": ("dqn_easy_cave.pt",),
    "REINFORCE": ("reinforce.npz",),
    "A2C": ("actor.npz", "critic.npz"),
    "PPO": ("ppo.npz",),
}

# evaluation settings
EVAL_EPSILON = 0.05  # Used only for stochastic Q-learning/DQN evaluation.


def load_agents(output_dir=OUTPUT_DIR, seed=50, checkpoints=None):
    """Load available models; skip a model if any required weight file is missing."""
    output_dir = Path(output_dir)
    agents = {"Random": RandomAgent(6, seed=seed)}
    training_maps = {"Random": None}
    for name, filenames in (CHECKPOINTS if checkpoints is None else checkpoints).items():
        missing = [filename for filename in filenames if not (output_dir / filename).is_file()]
        if missing:
            print(f"Skipping {name}: missing {', '.join(missing)}")
            continue
        path = output_dir / filenames[0]
        # Q-Learning: q-table and metadata (.npz)
        if name == "Q-learning":
            with np.load(path, allow_pickle=False) as data:
                metadata = json.loads(str(data["metadata"]))
            agent = QLearningAgent(metadata, seed=seed)
        # DQN: PyTorch model and metadata (.pt)
        elif name == "DQN":
            data = torch.load(path, map_location="cpu", weights_only=True)
            state_size, action_size, hidden_size = data["architecture"]
            agent = DQN(s_size=state_size, a_size=action_size, h_size=hidden_size,
                        metadata=data["metadata"], seed=seed)
        # PG, A2C, PPO: network weight arrays and metadata (.npz)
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


def run_suite(output_dir=OUTPUT_DIR, n_episodes=50, seed=50, max_steps=100,
              *, protocol="greedy", mode="fast_sim", maps=MAPS, agent_names=None, viewer=None,
              checkpoints=None, eval_epsilon=EVAL_EPSILON):
    """Evaluate with protocol="greedy" or "stochastic" in the chosen mode.

    Stochastic evaluation samples learned policies and uses eval_epsilon for
    Q-learning/DQN. The random baseline remains random in either mode.
    """
    if protocol not in ("greedy", "stochastic"):
        raise ValueError(f"Unknown evaluation protocol: {protocol}")
    stochastic = protocol == "stochastic"
    if n_episodes < 1 or max_steps < 1:
        raise ValueError("Episode count and step limit must be positive")
    if not 0 <= eval_epsilon <= 1:
        raise ValueError("Evaluation epsilon must be between 0 and 1")
    if mode not in ("fast_sim", "craftground"):
        raise ValueError(f"Unknown environment mode: {mode}")
    if not maps or any(name not in MAPS for name in maps):
        raise ValueError("Select at least one supported cave")
    output_dir = Path(output_dir)
    torch.set_num_threads(1)
    checkpoint_files = CHECKPOINTS if checkpoints is None else checkpoints
    agents, training_maps = load_agents(output_dir, seed, checkpoint_files)
    if agent_names is not None:
        missing = set(agent_names) - agents.keys()
        if missing:
            raise ValueError(f"Requested agents unavailable: {', '.join(sorted(missing))}")
        agents = {name: agents[name] for name in agent_names}
        if not agents:
            raise ValueError("Select at least one agent")
    rows = []
    for map_name in maps:
        env = MCEnv(map_name=map_name, mode=mode, max_steps=max_steps)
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
                # Seed once per model/map pair, not once per episode.
                value_based = name in ("Q-learning", "DQN")
                if value_based:
                    agent.epsilon = eval_epsilon if stochastic else 0.0
                policy_mode = ("random" if name == "Random" else "greedy" if not stochastic
                               else "epsilon-greedy" if value_based else "sampled")
                metrics = evaluate_agent(env, lambda obs, info: agent.act(obs, explore=stochastic),
                                         n_eval_episodes=n_episodes, seed=seed,
                                         viewer=viewer, agent_name=name)
                # Strict JSON uses null, rather than NaN, when no episode succeeds.
                metrics = {k: None if isinstance(v, float) and not np.isfinite(v) else v
                           for k, v in metrics.items()}
                rows.append({"map": map_name, "agent": name,
                             "training_map": training_maps[name],
                             "evaluation_kind": evaluation_kind, "policy_mode": policy_mode,
                             "eval_epsilon": agent.epsilon if value_based else None, **metrics})
        finally:
            env.close()
    return {
        "settings": {"mode": mode, "episodes_per_pair": n_episodes,
                     "seed": seed, "max_steps": max_steps, "explore": stochastic,
                     "policy": protocol,
                     "eval_epsilon": eval_epsilon if stochastic else 0.0,
                     "rng_reset_per_pair": True},
        "checkpoint_sha256": {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
                              for agent_name in agents if agent_name in checkpoint_files
                              for name in checkpoint_files[agent_name]},
        "notes": ["Fixed caves: reset seeds do not create new layouts.",
                  "Legacy checkpoints without metadata have an unknown training map.",
                  "Q-learning uses target-cave state decoding with the unchanged saved Q-table.",
                  "This evaluates existing checkpoints; it does not train map-specific models.",
                  "Sampled policy actions and epsilon-greedy exploration are different evaluation protocols."],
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


MODEL_CONFIGS = {
    "Q-learning": "q_learning", "DQN": "dqn", "REINFORCE": "policy_gradient",
    "A2C": "actor_critic", "PPO": "ppo",
}


def run_configured(show_viewer=True, *, protocol="greedy", eval_epsilon=EVAL_EPSILON):
    """Evaluate each available checkpoint using its own training module's config."""
    reports = []
    baseline_setups = set()
    for name, module in MODEL_CONFIGS.items():
        config = importlib.import_module(f"src.models.{module}.config")
        paths = ([config.ACTOR_WEIGHT_PATH, config.CRITIC_WEIGHT_PATH] if name == "A2C"
                 else [config.MODEL_PATH])
        paths = [Path(path) for path in paths]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            print(f"Skipping {name}: missing {', '.join(missing)}", flush=True)
            continue
        mode = config.MODE
        maps = [config.MAP_NAME]
        episodes = config.EVAL_EPISODES
        max_steps = config.MAX_STEPS
        seed = config.SEED
        # Share one random baseline when models use identical evaluation settings.
        setup = (mode, config.MAP_NAME, episodes, max_steps, seed)
        names = [name] if setup in baseline_setups else ["Random", name]
        print(f"{name}: mode={mode}, maps={maps}, episodes={episodes}, "
              f"max_steps={max_steps}, seed={seed}, protocol={protocol}, "
              f"eval_epsilon={eval_epsilon if protocol == 'stochastic' else 0.0}, viewer={show_viewer}", flush=True)
        viewer = (CraftGroundViewer() if mode == "craftground" else FastSimViewer()) if show_viewer else None
        try:
            report = run_suite(n_episodes=episodes, seed=seed, max_steps=max_steps,
                               protocol=protocol, mode=mode, maps=maps, agent_names=names, viewer=viewer,
                               checkpoints={name: tuple(map(str, paths))},
                               eval_epsilon=eval_epsilon)
        finally:
            if viewer is not None:
                viewer.close()
        # Preserve per-agent settings when configs use different environments or budgets.
        for row in report["results"]:
            row.update(mode=mode, seed=seed, max_steps=max_steps)
        reports.append(report)
        baseline_setups.add(setup)
    if not reports:
        raise FileNotFoundError("No configured checkpoints found; train an agent first.")
    return {
        "settings": {"source": "per-model configs", "runs": [r["settings"] for r in reports]},
        "checkpoint_sha256": {k: v for r in reports for k, v in r["checkpoint_sha256"].items()},
        "notes": reports[0]["notes"],
        "results": [row for r in reports for row in r["results"]],
    }


def main():
    try:
        report = run_configured(show_viewer=False, protocol="greedy") # change to True to show rendering
    except KeyboardInterrupt:
        print("Evaluation stopped; no results saved.")
        return
    save_results(report, OUTPUT_DIR)
    for row in report["results"]:
        print(f"{row['mode']:12} {row['map']:12} {row['agent']:10} | success {row['success_rate']:.0%} "
              f"| return {row['mean_reward']:.2f} | steps {row['mean_steps']:.1f} "
              f"| policy={row['policy_mode']} | epsilon={row['eval_epsilon']}")
    print(f"Saved evaluation_all_caves.json and .csv to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
