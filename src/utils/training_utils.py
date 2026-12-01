import csv
import random
import torch
import hashlib
from pathlib import Path
import numpy as np


def seed_training(seed):
    """Repeat initialization and sampled actions for a chosen training seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cave_metadata(env):
    """ Return metadata about the cave environment. """
    return {
        "format": 1, "observation": "cave34", "map": env.cave_map.name,
        "shape": list(env.cave_map.grid.shape),
        "diamonds": env.cave_map.total_diamonds,
        "grid_hash": hashlib.sha256(env.cave_map.grid.tobytes()).hexdigest(),
        "actions": int(env.action_space.n),
        "reward": [env.diamond_reward, env.lava_penalty, env.step_penalty,
                   env.use_distance_bonus, env.distance_bonus_weight],
    }


class TrainingLog:
    """ Record each training episode and summarize recent progress. """
    def __init__(self, path=None, every=100, disp=True):
        self.every = every
        self.disp = disp
        self.recent = []
        self.file = None
        self.writer = None
        if path is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.file = path.open("w", newline="")
            self.writer = csv.DictWriter(self.file, fieldnames=[
                "episode", "reward", "steps", "success", "diamonds", "lava", "timeout", "epsilon", "loss"
            ])
            self.writer.writeheader()

    def record(self, episode, episodes, reward, info, truncated, epsilon, loss=None):
        row = dict(episode=episode, reward=reward, steps=info["steps"],
                   success=int(info["is_success"]), diamonds=info["diamonds_collected"],
                   lava=int(info["in_lava"]), timeout=int(truncated), epsilon=epsilon,
                   loss="" if loss is None else loss)
        if self.writer:
            self.writer.writerow(row)
            self.file.flush()

        if not self.disp:
            return
        
        self.recent.append(row)
        if episode % self.every == 0 or episode == episodes:
            print(f"\rEpisode {episode:>5}/{episodes:<5} | " # \r to overwrite tdqm progress bars
                  f"success {np.mean([r['success'] for r in self.recent]):>3.0%} | "
                  f"reward {np.mean([r['reward'] for r in self.recent]):>6.1f} | "
                  f"epsilon {epsilon:>5.3f}\033[K", flush=True) # \033[K to clear the rest of the printed line
            self.recent.clear()

    def close(self):
        if self.file:
            self.file.close()
