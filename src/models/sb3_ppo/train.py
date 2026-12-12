# parallel stable-baselines3 PPO training script for procedural 3d minecraft caves.
# supports cardinal (6 compass/jump/mine actions) and egocentric (5 turn/forward/jump/mine actions) modes,
# flat 34-float mlp or 2.5d-cnn voxel extractors, held-out validation csv logs, and dual (.zip + .pt) checkpoints.

import argparse
import csv
import os
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from src.environment import MCEnv
from src.models.sb3_ppo.checkpoint import (
    build_ppo_model,
    predict_sb3_action,
    save_sb3_checkpoint,
)
from src.procedural_caves import (
    TRAIN_SEED_END,
    TRAIN_SEED_START,
    get_val_caves,
)


class RewardScaleWrapper(gym.RewardWrapper):
    """ Multiply training rewards by a small factor so critic loss stays balanced with policy gradients. """

    def __init__(self, env, scale=0.01):
        super().__init__(env)
        self.scale = float(scale)

    def reward(self, reward):
        # raw cave rewards are +100 (diamond) and -100 (lava); scaling by 0.01 puts them near -1 to +1
        # without scaling, squared critic loss gets huge and overwhelms the shared cnn's policy updates
        return float(reward) * self.scale


class LinearLRSchedule:
    """ Decay learning rate linearly from initial_lr down to final_lr over training. """

    def __init__(self, initial_lr, final_lr=3e-5):
        # storing two floats on a top-level class instead of a lambda avoids version-specific function errors
        # when loading a colab (python 3.13) .zip checkpoint locally (python 3.11), since pickle saves only
        # the class name and these two numbers instead of raw function code
        self.initial_lr = float(initial_lr)
        self.final_lr = float(final_lr)

    def __call__(self, progress_remaining):
        # sb3 passes progress_remaining starting at 1.0 at step 0 and dropping linearly to 0.0 at the end
        return self.final_lr + float(progress_remaining) * (self.initial_lr - self.final_lr)


def make_linear_lr_schedule(initial_lr, final_lr=3e-5):
    """ Return a linear learning-rate schedule decaying from initial_lr down to final_lr. """
    return LinearLRSchedule(initial_lr=initial_lr, final_lr=final_lr)


def make_train_env_fn(
    rank,
    seed,
    action_mode,
    obs_mode,
    max_steps,
    step_penalty,
    turn_penalty,
    explore_bonus,
    reward_scale=0.01,
    procedural_tier="in_dist",
    seed_range=(TRAIN_SEED_START, TRAIN_SEED_END),
    single_thread_worker=False,
):
    """ Return a zero-arg builder function that creates one training cave worker for SB3. """

    def _init():
        # sb3's parallel env wrappers call _init() once per worker so each worker owns its own simulator
        # keep subprocess workers single-threaded so pytorch does not fight over cpu cores across workers
        if single_thread_worker:
            torch.set_num_threads(1)

        # run in fast_sim (pure numpy simulator) sampling training caves from seed_range (default 0 to 99999)
        env = MCEnv(
            mode="fast_sim",
            max_steps=max_steps,
            action_mode=action_mode,
            obs_mode=obs_mode,
            step_penalty=step_penalty,
            turn_penalty=turn_penalty,
            explore_bonus=explore_bonus,
            procedural_tier=procedural_tier,
            procedural_seed_range=seed_range,
        )
        # scale rewards only during training so evaluation still measures true unscaled cave returns
        if reward_scale != 1.0:
            env = RewardScaleWrapper(env, scale=reward_scale)

        # offset the seed by worker index (rank 0 to n_envs - 1) so parallel workers explore different caves
        env.reset(seed=int(seed) + int(rank))

        # Monitor records finished training episodes into sb3's rolling ep_info_buffer (return is scaled,
        # while the three extra info_keywords stay raw unscaled stats for logging training win rate)
        return Monitor(env, info_keywords=("is_success", "in_lava", "diamonds_collected"))

    return _init


@torch.no_grad()
def evaluate_on_caves(
    predict_fn,
    caves,
    action_mode="egocentric",
    obs_mode="voxel_7x5x7",
    max_steps=200,
    seed=50,
):
    """ Run a policy across a fixed list of caves using standard unscaled rewards and return metrics. """
    # always evaluate with standard unscaled rewards (+100 diamond, -100 lava, -1 step, -0.2 turn,
    # no exploration bonus) so models trained with different shaping bonuses are judged on the same scale
    # reuse one MCEnv instance and swap cave layouts via reset(options={"cave_map": cave})
    env = MCEnv(
        cave_map=caves[0],
        mode="fast_sim",
        max_steps=max_steps,
        action_mode=action_mode,
        obs_mode=obs_mode,
        step_penalty=-1.0,
        turn_penalty=-0.2,
        explore_bonus=0.0,
    )

    rewards = []
    steps_list = []
    success_steps = []
    diamonds_collected = []
    diamonds_total = []
    successes = []
    lava_deaths = []
    timeouts = []

    try:
        # roll out one episode per cave using repeatable reset seeds (action determinism depends on predict_fn)
        for idx, cave in enumerate(caves):
            obs, info = env.reset(seed=int(seed) + idx, options={"cave_map": cave})
            ep_reward = 0.0
            steps = 0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action = int(predict_fn(obs, info))
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += float(reward)
                steps += 1

            # record per-episode outcome (timeout means hitting max_steps without collecting all diamonds)
            is_success = bool(info["is_success"])
            in_lava = bool(info["in_lava"])
            collected = int(info["diamonds_collected"])
            total_d = max(1, int(cave.total_diamonds))

            rewards.append(ep_reward)
            steps_list.append(steps)
            diamonds_collected.append(collected)
            diamonds_total.append(total_d)
            successes.append(int(is_success))
            lava_deaths.append(int(in_lava))
            timeouts.append(int(truncated and not is_success))
            if is_success:
                success_steps.append(steps)
    finally:
        env.close()

    # aggregate metrics across all caves (diamonds_found_pct is total found over total present;
    # mean_steps_success stays None if the policy solved zero caves)
    total_possible = max(1, sum(diamonds_total))
    return {
        "n_episodes": len(caves),
        "win_rate": float(np.mean(successes)),
        "diamonds_found_pct": float(sum(diamonds_collected) / total_possible),
        "avg_diamonds": float(np.mean(diamonds_collected)),
        "lava_death_rate": float(np.mean(lava_deaths)),
        "timeout_rate": float(np.mean(timeouts)),
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_steps": float(np.mean(steps_list)),
        "mean_steps_success": float(np.mean(success_steps)) if success_steps else None,
    }


class ProceduralEvalCallback(BaseCallback):
    """ Periodically evaluate on held-out validation caves, log CSV rows, and save best checkpoints. """

    def __init__(
        self,
        val_caves,
        save_dir,
        config,
        eval_freq=500000,
        eval_max_steps=200,
        eval_seed=50,
        verbose=1,
    ):
        # sb3 BaseCallback attaches self.model and self.num_timesteps, then calls our hooks during model.learn()
        super().__init__(verbose=verbose)
        self.val_caves = list(val_caves)
        self.save_dir = Path(save_dir)
        self.config = dict(config)
        self.eval_freq = int(eval_freq)
        self.eval_max_steps = int(eval_max_steps)
        self.eval_seed = int(eval_seed)

        self.csv_path = self.save_dir / "training_progress.csv"
        self.start_time = None
        self.next_eval_step = 0
        self._last_eval_step = None
        # start lower than any real (win_rate, diamonds_found_pct, mean_reward) tuple so the first eval always saves
        self.best_score = (-1.0, -1.0, float("-inf"))
        self.best_metrics = None
        self._csv_file = None
        self._writer = None

    def _on_training_start(self):
        # called once by sb3 before any gradient updates: open the csv log and record an untrained step-0 baseline
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.start_time = time.time()
        self._csv_file = self.csv_path.open("w", newline="")
        self._writer = csv.DictWriter(
            self._csv_file,
            fieldnames=[
                "timesteps",
                "wall_time_sec",
                "win_rate",
                "diamonds_found_pct",
                "avg_diamonds",
                "lava_death_rate",
                "timeout_rate",
                "mean_reward",
                "mean_steps",
            ],
        )
        self._writer.writeheader()
        self._csv_file.flush()
        self._run_eval(timesteps=0)
        self.next_eval_step = self.eval_freq

    def _run_eval(self, timesteps):
        # switch to eval mode for greedy deterministic validation rollouts, then switch back to train mode
        self.model.policy.set_training_mode(False)
        metrics = evaluate_on_caves(
            predict_fn=lambda obs, info: predict_sb3_action(self.model, obs, deterministic=True),
            caves=self.val_caves,
            action_mode=self.config["action_mode"],
            obs_mode=self.config["obs_mode"],
            max_steps=self.eval_max_steps,
            seed=self.eval_seed,
        )
        self.model.policy.set_training_mode(True)
        self._last_eval_step = int(timesteps)

        elapsed = time.time() - self.start_time
        row = {
            "timesteps": int(timesteps),
            "wall_time_sec": round(elapsed, 2),
            "win_rate": round(metrics["win_rate"], 4),
            "diamonds_found_pct": round(metrics["diamonds_found_pct"], 4),
            "avg_diamonds": round(metrics["avg_diamonds"], 4),
            "lava_death_rate": round(metrics["lava_death_rate"], 4),
            "timeout_rate": round(metrics["timeout_rate"], 4),
            "mean_reward": round(metrics["mean_reward"], 3),
            "mean_steps": round(metrics["mean_steps"], 2),
        }
        # flush every row right away so csv progress is never lost if a long colab session disconnects
        self._writer.writerow(row)
        self._csv_file.flush()

        # compare tuples left-to-right: win rate first, then diamonds found fraction, then mean reward
        score = (metrics["win_rate"], metrics["diamonds_found_pct"], metrics["mean_reward"])
        is_best = score > self.best_score
        if is_best:
            self.best_score = score
            self.best_metrics = dict(row)
            cfg = dict(self.config, best_val=self.best_metrics)
            save_sb3_checkpoint(self.model, self.save_dir, name="best_model", config=cfg)

        if self.verbose:
            fps = int(timesteps / max(1e-6, elapsed)) if timesteps > 0 else 0
            tag = " *best*" if is_best else ""
            # read sb3's rolling queue of recent finished training episodes (filled by Monitor) to compare
            # stochastic training exploration (tr_win) against greedy validation performance (val_win)
            ep_buf = list(self.model.ep_info_buffer) if self.model.ep_info_buffer else []
            tr_win = (
                float(np.mean([e.get("is_success", 0) for e in ep_buf])) if ep_buf else 0.0
            )
            tr_diam = (
                float(np.mean([e.get("diamonds_collected", 0) for e in ep_buf])) if ep_buf else 0.0
            )
            print(
                f"[{self.config['run_name']}] steps={timesteps:,} ({elapsed:.0f}s, {fps:,} fps) | "
                f"val_win={metrics['win_rate']:.1%} diam={metrics['diamonds_found_pct']:.1%} "
                f"lava={metrics['lava_death_rate']:.1%} ret={metrics['mean_reward']:.1f} "
                f"len={metrics['mean_steps']:.1f} | tr_win={tr_win:.1%} tr_d={tr_diam:.2f}{tag}",
                flush=True,
            )

    def _on_step(self):
        # called after every parallel step; num_timesteps jumps by n_envs (e.g. 64) each call instead of 1,
        # so we check >= next_eval_step and advance with a while loop rather than using modulo
        if self.num_timesteps >= self.next_eval_step:
            self._run_eval(timesteps=self.num_timesteps)
            while self.next_eval_step <= self.num_timesteps:
                self.next_eval_step += self.eval_freq
        # returning True tells sb3 to keep training (False would stop early)
        return True

    def _on_training_end(self):
        # called once when model.learn() finishes: run one final eval if we ended between scheduled checkpoints
        if self.num_timesteps > 0 and self.num_timesteps != self._last_eval_step:
            self._run_eval(timesteps=self.num_timesteps)
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None


def train_sb3_ppo(
    run_name,
    save_dir,
    action_mode="egocentric",
    obs_mode="voxel_7x5x7",
    total_timesteps=15_000_000,
    n_envs=64,
    n_steps=128,
    batch_size=512,
    n_epochs=4,
    learning_rate=3e-4,
    final_lr=3e-5,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.03,
    vf_coef=0.5,
    max_grad_norm=0.5,
    features_dim=256,
    max_steps=200,
    step_penalty=-0.4,
    turn_penalty=-0.2,
    explore_bonus=0.15,
    reward_scale=0.01,
    eval_freq=500_000,
    n_val_caves=25,
    seed=50,
    device="auto",
    use_subproc=None,
):
    """ Train an SB3 PPO agent across parallel procedural 3D caves and save best and final checkpoints. """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # SubprocVecEnv runs workers in separate cpu processes (good on 8+ core machines), while DummyVecEnv
    # loops through workers in one python process (faster on 2-core vms where multiprocessing overhead hurts)
    if use_subproc is None:
        use_subproc = (os.cpu_count() or 2) >= 8 and n_envs > 1

    # load fixed held-out validation caves (standard "in_dist" training sizes, disjoint seeds from 100000 up)
    val_caves = get_val_caves(tier="in_dist", n=n_val_caves)

    # build one training env factory per worker (by default, training uses lighter step_penalty=-0.4 and
    # +0.15 explore_bonus to encourage cave exploration, plus 0.01 reward_scale for critic stability)
    env_fns = [
        make_train_env_fn(
            rank=i,
            seed=seed,
            action_mode=action_mode,
            obs_mode=obs_mode,
            max_steps=max_steps,
            step_penalty=step_penalty,
            turn_penalty=turn_penalty,
            explore_bonus=explore_bonus,
            reward_scale=reward_scale,
            single_thread_worker=bool(use_subproc),
        )
        for i in range(n_envs)
    ]

    # spawn worker subprocesses before building the pytorch gpu model so forkserver starts clean child
    # processes without copying active cuda state (which can hang or crash)
    if use_subproc and n_envs > 1:
        vec_env = SubprocVecEnv(env_fns, start_method="forkserver")
    else:
        vec_env = DummyVecEnv(env_fns)

    # collect full run config (written to config.json alongside checkpoints so reloading knows the architecture)
    net_arch = {"pi": [128, 128], "vf": [128, 128]}
    config = {
        "run_name": run_name,
        "action_mode": action_mode,
        "obs_mode": obs_mode,
        "total_timesteps": int(total_timesteps),
        "n_envs": int(n_envs),
        "n_steps": int(n_steps),
        "batch_size": int(batch_size),
        "n_epochs": int(n_epochs),
        "learning_rate": float(learning_rate),
        "final_lr": float(final_lr),
        "gamma": float(gamma),
        "gae_lambda": float(gae_lambda),
        "clip_range": float(clip_range),
        "ent_coef": float(ent_coef),
        "vf_coef": float(vf_coef),
        "max_grad_norm": float(max_grad_norm),
        "features_dim": int(features_dim),
        "net_arch": net_arch,
        "max_steps": int(max_steps),
        "train_reward": {
            "step_penalty": float(step_penalty),
            "turn_penalty": float(turn_penalty),
            "explore_bonus": float(explore_bonus),
            "reward_scale": float(reward_scale),
        },
        "seed": int(seed),
        "device": str(device),
    }

    # decay learning rate linearly when final_lr < learning_rate; otherwise keep it constant
    lr_arg = (
        make_linear_lr_schedule(learning_rate, final_lr)
        if final_lr < learning_rate
        else float(learning_rate)
    )

    t0 = time.time()
    try:
        # build ppo model (each update collects n_envs * n_steps transitions; verbose=0 because our callback prints logs)
        model = build_ppo_model(
            env=vec_env,
            obs_mode=obs_mode,
            learning_rate=lr_arg,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            features_dim=features_dim,
            net_arch=net_arch,
            device=device,
            seed=seed,
            verbose=0,
        )

        print(
            f"Starting {run_name} on {device} | action={action_mode}, obs={obs_mode}, "
            f"n_envs={n_envs}, steps={total_timesteps:,}, ent={ent_coef}",
            flush=True,
        )

        # attach periodic held-out validation callback and run the main ppo training loop
        callback = ProceduralEvalCallback(
            val_caves=val_caves,
            save_dir=save_dir,
            config=config,
            eval_freq=eval_freq,
            eval_max_steps=max_steps,
            eval_seed=seed,
            verbose=1,
        )
        model.learn(total_timesteps=int(total_timesteps), callback=callback, progress_bar=False)

        # save final weights and summary metadata once training finishes
        elapsed = time.time() - t0
        config["wall_time_sec"] = round(elapsed, 2)
        config["best_val"] = callback.best_metrics
        save_sb3_checkpoint(model, save_dir, name="final_model", config=config)

        # ensure best_model always exists even on very short smoke tests
        if not (save_dir / "best_model.zip").is_file():
            save_sb3_checkpoint(model, save_dir, name="best_model", config=config)

        print(
            f"Finished {run_name} in {elapsed:.1f}s ({int(total_timesteps / max(1e-6, elapsed)):,} fps) | "
            f"best_val={callback.best_metrics}",
            flush=True,
        )
        return config
    finally:
        # always shut down worker subprocesses cleanly even if training fails or is interrupted
        vec_env.close()


def build_parser():
    """ Build CLI argument parser for standalone SB3 PPO training runs. """
    parser = argparse.ArgumentParser(description="Train SB3 PPO on procedural 3D Minecraft caves")
    # run paths and environment observation/action modes
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--action-mode", default="egocentric", choices=("cardinal", "egocentric"))
    parser.add_argument(
        "--obs-mode", default="voxel_7x5x7", choices=("legacy", "voxel_5x5x5", "voxel_7x5x7")
    )
    # ppo rollout, batch, and optimizer settings (other ppo params use train_sb3_ppo defaults)
    parser.add_argument("--timesteps", type=int, default=15_000_000)
    parser.add_argument("--n-envs", type=int, default=64)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--final-lr", type=float, default=3e-5)
    parser.add_argument("--ent-coef", type=float, default=0.03)
    parser.add_argument("--features-dim", type=int, default=256)
    # episode length, training reward shaping, and held-out validation settings
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--step-penalty", type=float, default=-0.4)
    parser.add_argument("--turn-penalty", type=float, default=-0.2)
    parser.add_argument("--explore-bonus", type=float, default=0.15)
    parser.add_argument("--reward-scale", type=float, default=0.01)
    parser.add_argument("--eval-freq", type=int, default=500_000)
    parser.add_argument("--n-val-caves", type=int, default=25)
    # seed, device, and multiprocessing toggle
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dummy-vec", action="store_true")
    return parser


def main():
    """ Parse CLI arguments and run one SB3 PPO training session. """
    args = build_parser().parse_args()
    train_sb3_ppo(
        run_name=args.run_name,
        save_dir=args.save_dir,
        action_mode=args.action_mode,
        obs_mode=args.obs_mode,
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        learning_rate=args.lr,
        final_lr=args.final_lr,
        ent_coef=args.ent_coef,
        features_dim=args.features_dim,
        max_steps=args.max_steps,
        step_penalty=args.step_penalty,
        turn_penalty=args.turn_penalty,
        explore_bonus=args.explore_bonus,
        reward_scale=args.reward_scale,
        eval_freq=args.eval_freq,
        n_val_caves=args.n_val_caves,
        seed=args.seed,
        device=args.device,
        # --dummy-vec forces single-process DummyVecEnv; None auto-selects based on cpu count
        use_subproc=False if args.dummy_vec else None,
    )


if __name__ == "__main__":
    main()
