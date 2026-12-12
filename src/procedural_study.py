# training and evaluation cli for our procedural 3d minecraft cave generalization study.
# subcommands (run from repo root):
#   python -m src.procedural_study train-dqn-single (train fallback custom dqn on fixed easy_cave)
#   python -m src.procedural_study train-dqn-multicave (train custom dqn on random procedural caves)
#   python -m src.procedural_study train-sb3 --configs sb3_c_ego_7x5x7 (train sb3 ppo variants)
#   python -m src.procedural_study evaluate (evaluate all saved checkpoints across all 6 cave suites)
#
# benchmark suites evaluated in `evaluate`:
#   fixed starter caves: easy_cave (7x4x7), medium_cave (10x4x10), hard_cave (12x4x12)
#   procedural_in_dist: 50 unseen training-size caves (9 to 12 wide, 1 to 2 diamonds, seeds 200000+)
#   procedural_ood: 50 larger out-of-distribution caves (14 to 16 wide, 2 to 3 diamonds, seeds 300000+)
#   procedural_ood_xl: 50 extra-large unseen caves (18 to 20 wide, 3 to 4 diamonds, seeds 400000+)
#
# two important evaluation rules:
# 1) even though multi-cave training uses shaped exploration rewards, evaluation always uses standard
#    unscaled rewards (+100 diamond, -100 lava, -1.0 move/mine, -0.2 egocentric turn, 0.0 explore bonus).
# 2) evaluation runs both a deterministic pass (always picking the highest-value/highest-probability action)
#    and a stochastic pass (sampling from policy probabilities, or 5% random moves for q-learning/dqn)
#    to measure how often greedy policies get trapped in repeating loops in locally observed caves.
# outputs are written to src/outputs/procedural_study/study_results.{csv,json} and study_results_stochastic.csv.

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from src.cave_maps import get_cave_map
from src.environment import MCEnv
from src.models import A2C, DQN, PG, PPOAgent, QLearningAgent, RandomAgent
from src.models.dqn import config as dqn_config
from src.models.sb3_ppo import (
    evaluate_on_caves,
    load_sb3_checkpoint,
    load_sb3_from_pt,
    predict_sb3_action,
    train_sb3_ppo,
)
from src.procedural_caves import (
    EVAL_IN_DIST_SEED_START,
    EVAL_OOD_SEED_START,
    EVAL_OOD_XL_SEED_START,
    TRAIN_SEED_END,
    TRAIN_SEED_START,
    get_eval_caves,
    get_val_caves,
)
from src.utils.training_utils import cave_metadata


REPO_ROOT = Path(__file__).resolve().parent.parent
# OUTPUTS_ROOT holds the fixed-cave checkpoints; STUDY_DIR holds multi-cave runs and evaluation tables
OUTPUTS_ROOT = REPO_ROOT / "src" / "outputs"
STUDY_DIR = OUTPUTS_ROOT / "procedural_study"

# controlled comparison setups for stable-baselines3 ppo, all trained on random in_dist (9 to 12 wide) caves.
# each step changes one part of the observation or action design while keeping ppo settings matched:
#   group A: cardinal compass actions (N/S/E/W/Jump/Mine) + flat 34-float legacy state vector
#   group B1 / B2: cardinal actions + 5x5x5 or 7x5x7 local 3d voxel grid fed into our 2.5d-cnn
#   group C1 / C2: heading-relative egocentric actions (Turn L/R/Forward/Jump/Mine) + rotated voxel grid
# shared training defaults: 64 parallel envs, 128 rollout steps per env, lr linearly decaying 3e-4 to 3e-5,
# ent_coef=0.03, and validation every 500k steps on 25 held-out caves.
# our main model (sb3_c_ego_7x5x7, labeled "Flagship" in display names) trains longer (15M steps vs 10M)
# with a smaller minibatch (512 vs 1024) for twice as many gradient updates per rollout epoch.
SB3_ABLATION_CONFIGS = {
    "sb3_a_cardinal_legacy": {
        "display_name": "SB3 PPO (Cardinal + Legacy 34-dim)",
        "ablation_group": "A: Cardinal + Legacy",
        "action_mode": "cardinal",
        "obs_mode": "legacy",
        "timesteps": 10_000_000,
        "n_envs": 64,
        "n_steps": 128,
        "batch_size": 1024,
        "n_epochs": 4,
        "lr": 3e-4,
        "final_lr": 3e-5,
        "ent_coef": 0.03,
        "eval_freq": 500_000,
    },
    "sb3_b_cardinal_5x5x5": {
        "display_name": "SB3 PPO (Cardinal + 2.5D-CNN 5x5x5)",
        "ablation_group": "B1: Cardinal + 5x5x5",
        "action_mode": "cardinal",
        "obs_mode": "voxel_5x5x5",
        "timesteps": 10_000_000,
        "n_envs": 64,
        "n_steps": 128,
        "batch_size": 1024,
        "n_epochs": 4,
        "lr": 3e-4,
        "final_lr": 3e-5,
        "ent_coef": 0.03,
        "eval_freq": 500_000,
    },
    "sb3_b_cardinal_7x5x7": {
        "display_name": "SB3 PPO (Cardinal + 2.5D-CNN 7x5x7)",
        "ablation_group": "B2: Cardinal + 7x5x7",
        "action_mode": "cardinal",
        "obs_mode": "voxel_7x5x7",
        "timesteps": 10_000_000,
        "n_envs": 64,
        "n_steps": 128,
        "batch_size": 1024,
        "n_epochs": 4,
        "lr": 3e-4,
        "final_lr": 3e-5,
        "ent_coef": 0.03,
        "eval_freq": 500_000,
    },
    "sb3_c_ego_5x5x5": {
        "display_name": "SB3 PPO (Egocentric + Rotated 2.5D-CNN 5x5x5)",
        "ablation_group": "C1: Egocentric + 5x5x5",
        "action_mode": "egocentric",
        "obs_mode": "voxel_5x5x5",
        "timesteps": 10_000_000,
        "n_envs": 64,
        "n_steps": 128,
        "batch_size": 1024,
        "n_epochs": 4,
        "lr": 3e-4,
        "final_lr": 3e-5,
        "ent_coef": 0.03,
        "eval_freq": 500_000,
    },
    "sb3_c_ego_7x5x7": {
        "display_name": "Flagship SB3 PPO (Egocentric + Rotated 2.5D-CNN 7x5x7)",
        "ablation_group": "C2: Flagship Egocentric + 7x5x7",
        "action_mode": "egocentric",
        "obs_mode": "voxel_7x5x7",
        "timesteps": 15_000_000,
        "n_envs": 64,
        "n_steps": 128,
        "batch_size": 512,
        "n_epochs": 4,
        "lr": 3e-4,
        "final_lr": 3e-5,
        "ent_coef": 0.03,
        "eval_freq": 500_000,
    },
}


def train_single_cave_dqn(save_path=None, seed=dqn_config.SEED):
    """ Train our custom PyTorch DQN on fixed easy_cave with default config and save a fallback checkpoint. """
    # save into STUDY_DIR by default (used by evaluate only if src/outputs/dqn_easy_cave.pt is missing)
    save_path = Path(save_path) if save_path is not None else (STUDY_DIR / "dqn_easy_cave.pt")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # small 64-unit mlp runs faster on single-threaded cpu without thread-sync overhead
    torch.set_num_threads(1)
    env = MCEnv(map_name="easy_cave", mode="fast_sim", max_steps=dqn_config.MAX_STEPS)
    try:
        # note: agent.train() uses dqn_config.SEED internally for env resets, so seed sets network/replay/eval rng
        agent = DQN(
            s_size=env.obs_dim,
            a_size=int(env.action_space.n),
            h_size=dqn_config.HIDDEN_SIZE,
            lr=dqn_config.LR,
            gamma=dqn_config.GAMMA,
            batch_size=dqn_config.BATCH_SIZE,
            buffer_capacity=dqn_config.BUFFER_CAPACITY,
            learning_starts=dqn_config.LEARNING_STARTS,
            target_update_freq=dqn_config.TARGET_UPDATE_FREQ,
            device="cpu",
            seed=seed,
            metadata=cave_metadata(env),
        )
        agent.train(
            env,
            n_episodes=dqn_config.TRAIN_EPISODES,
            log_interval=250,
            log_path=None,
            disp=True,
        )
        agent.save(save_path)

        # quick greedy check on easy_cave to verify the saved weights solve the training map
        metrics = evaluate_on_caves(
            predict_fn=lambda obs, info: int(agent.act(obs, explore=False)),
            caves=[get_cave_map("easy_cave")],
            action_mode="cardinal",
            obs_mode="legacy",
            max_steps=dqn_config.MAX_STEPS,
            seed=seed,
        )
        print(
            f"Saved single-cave DQN to {save_path} | easy_cave win={metrics['win_rate']:.0%}, "
            f"steps={metrics['mean_steps']:.1f}, return={metrics['mean_reward']:.1f}",
            flush=True,
        )
        return save_path
    finally:
        env.close()


def train_multicave_scratch_dqn(
    save_dir=None,
    n_episodes=6000,
    max_steps=200,
    h_size=128,
    lr=5e-4,
    batch_size=64,
    buffer_capacity=25000,
    learning_starts=1000,
    target_update_freq=500,
    train_freq=4,
    eval_every=500,
    n_val_caves=25,
    seed=50,
    device="auto",
):
    """ Train our custom PyTorch DQN on random training-size procedural caves as a multi-cave baseline. """
    save_dir = Path(save_dir) if save_dir is not None else (STUDY_DIR / "dqn_multicave")
    save_dir.mkdir(parents=True, exist_ok=True)

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # held-out validation caves use seeds 100000+, completely disjoint from training seeds 0 to 99999
    val_caves = get_val_caves(tier="in_dist", n=n_val_caves)
    # training uses softer shaped rewards (-0.5 step, +0.5 new-tile bonus) to encourage exploring larger caves;
    # validation below still uses standard unshaped rewards (-1.0 step, 0.0 explore)
    env = MCEnv(
        mode="fast_sim",
        max_steps=max_steps,
        action_mode="cardinal",
        obs_mode="legacy",
        step_penalty=-0.5,
        explore_bonus=0.5,
        procedural_tier="in_dist",
        procedural_seed_range=(TRAIN_SEED_START, TRAIN_SEED_END),
    )

    # build a fixed metadata dict instead of cave_metadata(env) because DQN.load() checks exact metadata match
    # and procedural caves change shape and grid hash on every episode reset
    meta = {
        "format": 1,
        "observation": "cave34",
        "map": "procedural_in_dist",
        "action_mode": "cardinal",
        "obs_mode": "legacy",
        "actions": int(env.action_space.n),
    }
    agent = DQN(
        s_size=env.obs_dim,
        a_size=int(env.action_space.n),
        h_size=h_size,
        lr=lr,
        gamma=0.99,
        batch_size=batch_size,
        buffer_capacity=buffer_capacity,
        learning_starts=learning_starts,
        target_update_freq=target_update_freq,
        device=device,
        seed=seed,
        metadata=meta,
    )

    csv_path = save_dir / "training_progress.csv"
    # track best checkpoint lexicographically by (win_rate, diamonds_found_pct, mean_reward)
    best_score = (-1.0, -1.0, float("-inf"))
    best_val = None
    total_steps = 0
    t0 = time.time()

    # exponential epsilon decay from 1.0 toward the 0.05 floor (exp(-3) is ~0.05, finishing around 0.10)
    decay_rate = 3.0 / max(1, n_episodes)
    min_eps, max_eps = 0.05, 1.0

    try:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "episode",
                    "timesteps",
                    "wall_time_sec",
                    "epsilon",
                    "win_rate",
                    "diamonds_found_pct",
                    "avg_diamonds",
                    "lava_death_rate",
                    "timeout_rate",
                    "mean_reward",
                    "mean_steps",
                ],
            )
            writer.writeheader()

            for ep in range(1, n_episodes + 1):
                agent.epsilon = min_eps + (max_eps - min_eps) * float(np.exp(-decay_rate * (ep - 1)))
                state, _ = env.reset(seed=seed + ep)
                done = False

                while not done:
                    action = agent.act(state, explore=True)
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    # store terminated (not done) so hitting max_steps still bootstraps future q-values
                    agent.remember(state, action, reward, next_state, terminated)
                    total_steps += 1
                    # run one gradient step every train_freq steps so replay sampling does not bottleneck training
                    # (with train_freq=4 and target_update_freq=500 updates, target net syncs every 2000 env steps)
                    if total_steps % train_freq == 0:
                        agent.update()
                    state = next_state
                    done = terminated or truncated

                # evaluate deterministically on held-out caves at episode 1, every eval_every episodes, and at the end
                if ep == 1 or ep % eval_every == 0 or ep == n_episodes:
                    metrics = evaluate_on_caves(
                        predict_fn=lambda obs, info: int(agent.act(obs, explore=False)),
                        caves=val_caves,
                        action_mode="cardinal",
                        obs_mode="legacy",
                        max_steps=max_steps,
                        seed=seed,
                    )
                    elapsed = time.time() - t0
                    row = {
                        "episode": ep,
                        "timesteps": total_steps,
                        "wall_time_sec": round(elapsed, 2),
                        "epsilon": round(agent.epsilon, 4),
                        "win_rate": round(metrics["win_rate"], 4),
                        "diamonds_found_pct": round(metrics["diamonds_found_pct"], 4),
                        "avg_diamonds": round(metrics["avg_diamonds"], 4),
                        "lava_death_rate": round(metrics["lava_death_rate"], 4),
                        "timeout_rate": round(metrics["timeout_rate"], 4),
                        "mean_reward": round(metrics["mean_reward"], 3),
                        "mean_steps": round(metrics["mean_steps"], 2),
                    }
                    writer.writerow(row)
                    # flush right away so training_progress.csv stays intact if colab disconnects
                    f.flush()

                    score = (metrics["win_rate"], metrics["diamonds_found_pct"], metrics["mean_reward"])
                    tag = ""
                    if score > best_score:
                        best_score = score
                        best_val = dict(row)
                        agent.save(save_dir / "best_model.pt")
                        tag = " *best*"
                    print(
                        f"[dqn_multicave] ep={ep}/{n_episodes} steps={total_steps:,} ({elapsed:.0f}s) | "
                        f"eps={agent.epsilon:.3f} | win={metrics['win_rate']:.1%} | "
                        f"diam={metrics['diamonds_found_pct']:.1%} | lava={metrics['lava_death_rate']:.1%} | "
                        f"ret={metrics['mean_reward']:.1f}{tag}",
                        flush=True,
                    )

        # save final weights alongside best_model.pt and record run settings in config.json
        agent.save(save_dir / "final_model.pt")
        cfg = {
            "run_name": "dqn_multicave",
            "action_mode": "cardinal",
            "obs_mode": "legacy",
            "n_episodes": int(n_episodes),
            "total_timesteps": int(total_steps),
            "h_size": int(h_size),
            "lr": float(lr),
            "batch_size": int(batch_size),
            "buffer_capacity": int(buffer_capacity),
            "train_freq": int(train_freq),
            "max_steps": int(max_steps),
            "seed": int(seed),
            "device": str(device),
            "wall_time_sec": round(time.time() - t0, 2),
            "best_val": best_val,
        }
        (save_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        return cfg
    finally:
        env.close()


def _load_dqn_checkpoint(path, seed=50):
    """ Load a saved custom DQN checkpoint on CPU using its embedded architecture and metadata. """
    # inspect saved layer sizes and metadata first because DQN.load() requires exact metadata equality
    data = torch.load(path, map_location="cpu", weights_only=True)
    s_size, a_size, h_size = data["architecture"]
    agent = DQN(
        s_size=s_size,
        a_size=a_size,
        h_size=h_size,
        device="cpu",
        seed=seed,
        metadata=data["metadata"],
    )
    agent.load(path)
    return agent


def _make_random_predictor(n_actions, seed):
    """ Build a seeded uniform-random action predictor for baseline evaluation. """
    agent = RandomAgent(n_actions, seed=seed)

    def _predict(obs, info):
        return int(agent.act(obs))

    return _predict


def _make_q_predictor(trained_agent, env, seed, stochastic=False, eval_epsilon=0.05):
    """ Wrap a loaded tabular Q-table so it decodes state keys for whichever cave env is active. """
    # share the loaded q-table read-only while giving this evaluation suite a fresh seeded rng
    # value-based agents have no action probabilities, so stochastic mode uses 5% epsilon-greedy (matching evaluate.py)
    policy = QLearningAgent(cave_metadata(env), seed=seed)
    policy.q = trained_agent.q
    policy.epsilon = eval_epsilon if stochastic else 0.0

    def _predict(obs, info):
        # refresh metadata on every step because one MCEnv swaps caves across a multi-cave suite
        policy.metadata = cave_metadata(env)
        return int(policy.act(obs, explore=stochastic))

    return _predict


def _make_legacy_nn_predictor(agent, seed, stochastic=False, is_value_based=False, eval_epsilon=0.05):
    """ Wrap a custom PyTorch agent (DQN, REINFORCE, A2C, or PPO) for greedy or stochastic evaluation. """
    # reset per-agent numpy rng at the start of each (model, suite) pair for repeatable runs
    if hasattr(agent, "rng"):
        agent.rng = np.random.default_rng(seed)
    # dqn uses 5% epsilon-greedy in stochastic mode; policy-gradient agents (pg/a2c/ppo) sample from softmax probs
    if is_value_based and hasattr(agent, "epsilon"):
        agent.epsilon = eval_epsilon if stochastic else 0.0

    @torch.no_grad()
    def _predict(obs, info):
        # do not call agent.eval(): A2C overrides nn.Module.train(self, env, ...), so .eval() calls train(False) and crashes
        # PG and A2C also call np.argmax() directly on tensors, so torch.no_grad() is required (no dropout/batchnorm here)
        return int(agent.act(obs, explore=stochastic))

    return _predict


def _load_single_cave_scratch_models(seed=50):
    """ Load the random baseline plus whichever single-cave model checkpoints exist in src/outputs/. """
    # each entry dictionary describes one model and supplies make_predictor(env, seed, stochastic)
    # "Zero-Shot" in training_regime means the model trained only on fixed easy_cave and is tested on unseen caves
    entries = []

    entries.append(
        {
            "model_id": "random_cardinal",
            "display_name": "Random Baseline",
            "family": "Baseline",
            "training_regime": "Untrained Random",
            "action_mode": "cardinal",
            "obs_mode": "legacy",
            "checkpoint": None,
            "is_stochastic": True,
            # random agent ignores stochastic flag because every move is already uniform random
            "make_predictor": lambda env, s, stoch=False: _make_random_predictor(6, s),
        }
    )

    q_path = OUTPUTS_ROOT / "q_learning_easy_cave.npz"
    if q_path.is_file():
        with np.load(q_path, allow_pickle=False) as data:
            q_meta = json.loads(str(data["metadata"]))
        q_agent = QLearningAgent(q_meta, seed=seed)
        q_agent.load(q_path)
        entries.append(
            {
                "model_id": "scratch_q_learning",
                "display_name": "Q-Learning (Scratch)",
                "family": "Scratch Single-Cave",
                "training_regime": "Trained on Fixed easy_cave (Zero-Shot)",
                "action_mode": "cardinal",
                "obs_mode": "legacy",
                "checkpoint": str(q_path.relative_to(REPO_ROOT)),
                # marked stochastic even in greedy mode because unseen states have all-zero q-values
                # and greedy_policy breaks ties randomly, so fixed-cave eval runs 50 repeats instead of 10
                "is_stochastic": True,
                # default arg qa=q_agent binds the loaded agent immediately inside the lambda
                "make_predictor": lambda env, s, stoch=False, qa=q_agent: _make_q_predictor(
                    qa, env, s, stochastic=stoch
                ),
            }
        )

    # check the main outputs folder first, then fall back to the procedural_study copy from train_single_cave_dqn
    dqn_path = OUTPUTS_ROOT / "dqn_easy_cave.pt"
    if not dqn_path.is_file():
        dqn_path = STUDY_DIR / "dqn_easy_cave.pt"
    if dqn_path.is_file():
        dqn_agent = _load_dqn_checkpoint(dqn_path, seed=seed)
        entries.append(
            {
                "model_id": "scratch_dqn",
                "display_name": "DQN (Scratch)",
                "family": "Scratch Single-Cave",
                "training_regime": "Trained on Fixed easy_cave (Zero-Shot)",
                "action_mode": "cardinal",
                "obs_mode": "legacy",
                "checkpoint": str(dqn_path.relative_to(REPO_ROOT)),
                "is_stochastic": False,
                "make_predictor": lambda env, s, stoch=False, a=dqn_agent: _make_legacy_nn_predictor(
                    a, s, stochastic=stoch, is_value_based=True
                ),
            }
        )

    pg_path = OUTPUTS_ROOT / "reinforce.npz"
    if pg_path.is_file():
        # saved .npz files store raw model.parameters(); arr_0 is the first linear layer weight of shape (h_size, s_size)
        with np.load(pg_path, allow_pickle=False) as weights:
            h_size = int(weights["arr_0"].shape[0])
        pg_agent = PG(h_size=h_size, device="cpu", seed=seed)
        pg_agent.load(pg_path)
        entries.append(
            {
                "model_id": "scratch_reinforce",
                "display_name": "REINFORCE (Scratch)",
                "family": "Scratch Single-Cave",
                "training_regime": "Trained on Fixed easy_cave (Zero-Shot)",
                "action_mode": "cardinal",
                "obs_mode": "legacy",
                "checkpoint": str(pg_path.relative_to(REPO_ROOT)),
                "is_stochastic": False,
                "make_predictor": lambda env, s, stoch=False, a=pg_agent: _make_legacy_nn_predictor(
                    a, s, stochastic=stoch, is_value_based=False
                ),
            }
        )

    # a2c stores separate actor and critic weight files, so skip unless both are present
    actor_path = OUTPUTS_ROOT / "actor.npz"
    critic_path = OUTPUTS_ROOT / "critic.npz"
    if actor_path.is_file() and critic_path.is_file():
        with np.load(actor_path, allow_pickle=False) as weights:
            h_size = int(weights["arr_0"].shape[0])
        a2c_agent = A2C(h_size=h_size, device="cpu", seed=seed)
        a2c_agent.load(actor_path, critic_path)
        entries.append(
            {
                "model_id": "scratch_a2c",
                "display_name": "A2C (Scratch)",
                "family": "Scratch Single-Cave",
                "training_regime": "Trained on Fixed easy_cave (Zero-Shot)",
                "action_mode": "cardinal",
                "obs_mode": "legacy",
                "checkpoint": str(actor_path.relative_to(REPO_ROOT)),
                "is_stochastic": False,
                "make_predictor": lambda env, s, stoch=False, a=a2c_agent: _make_legacy_nn_predictor(
                    a, s, stochastic=stoch, is_value_based=False
                ),
            }
        )

    ppo_path = OUTPUTS_ROOT / "ppo.npz"
    if ppo_path.is_file():
        with np.load(ppo_path, allow_pickle=False) as weights:
            h_size = int(weights["arr_0"].shape[0])
        ppo_agent = PPOAgent(h_size=h_size, device="cpu", seed=seed)
        ppo_agent.load(ppo_path)
        entries.append(
            {
                "model_id": "scratch_ppo",
                "display_name": "PPO (Scratch)",
                "family": "Scratch Single-Cave",
                "training_regime": "Trained on Fixed easy_cave (Zero-Shot)",
                "action_mode": "cardinal",
                "obs_mode": "legacy",
                "checkpoint": str(ppo_path.relative_to(REPO_ROOT)),
                "is_stochastic": False,
                "make_predictor": lambda env, s, stoch=False, a=ppo_agent: _make_legacy_nn_predictor(
                    a, s, stochastic=stoch, is_value_based=False
                ),
            }
        )

    return entries


def _discover_trained_procedural_models(study_dir=STUDY_DIR, seed=50):
    """ Load multi-cave DQN and SB3 PPO runs, verifying every available .pt (and .zip) reloads on CPU. """
    study_dir = Path(study_dir)
    entries = []
    # reload_checks gets written to study_results.json to record that colab weights reload cleanly on local cpu
    reload_checks = []

    # 1) multi-cave scratch dqn baseline (only saves .pt checkpoints; prefer best_model.pt over final_model.pt)
    mc_dqn_dir = study_dir / "dqn_multicave"
    mc_dqn_ckpt = mc_dqn_dir / "best_model.pt"
    if not mc_dqn_ckpt.is_file():
        mc_dqn_ckpt = mc_dqn_dir / "final_model.pt"
    if mc_dqn_ckpt.is_file():
        agent = _load_dqn_checkpoint(mc_dqn_ckpt, seed=seed)
        # run a single greedy forward pass on easy_cave to verify every .pt file in dqn_multicave reloads cleanly
        test_env = MCEnv(map_name="easy_cave", mode="fast_sim", action_mode="cardinal", obs_mode="legacy")
        try:
            obs, _ = test_env.reset(seed=seed)
            act = int(agent.act(obs, explore=False))
            dqn_files = {}
            for p_p in sorted(mc_dqn_dir.glob("*.pt")):
                a_check = _load_dqn_checkpoint(p_p, seed=seed)
                dqn_files[p_p.name] = {"ok": True, "action": int(a_check.act(obs, explore=False))}
        finally:
            test_env.close()
        reload_checks.append(
            {
                "model_id": "dqn_multicave",
                "pt_path": str(mc_dqn_ckpt.relative_to(REPO_ROOT)),
                "pt_reload_ok": True,
                "sample_action": act,
                "all_files_verified": dqn_files,
            }
        )
        entries.append(
            {
                "model_id": "dqn_multicave",
                "display_name": "DQN (Multi-Cave Scratch)",
                "family": "Scratch Multi-Cave",
                "training_regime": "Procedural in_dist (Multi-Cave)",
                "action_mode": "cardinal",
                "obs_mode": "legacy",
                "checkpoint": str(mc_dqn_ckpt.relative_to(REPO_ROOT)),
                "is_stochastic": False,
                "make_predictor": lambda env, s, stoch=False, a=agent: _make_legacy_nn_predictor(
                    a, s, stochastic=stoch, is_value_based=True
                ),
            }
        )

    # 2) sb3 ppo runs: list the standard A, B1, B2, C1, C2 ladder first so output tables stay in logical order,
    # then append any extra custom run directories that contain config.json and at least one checkpoint
    ordered_dirs = [study_dir / run_id for run_id in SB3_ABLATION_CONFIGS if (study_dir / run_id).is_dir()]
    if study_dir.is_dir():
        for sub in sorted(study_dir.iterdir()):
            if sub.is_dir() and sub.name not in SB3_ABLATION_CONFIGS and sub.name != "dqn_multicave":
                has_ckpt = any(
                    (sub / fname).is_file()
                    for fname in ("best_model.zip", "final_model.zip", "best_model.pt", "final_model.pt")
                )
                if (sub / "config.json").is_file() and has_ckpt:
                    ordered_dirs.append(sub)

    for run_dir in ordered_dirs:
        cfg_path = run_dir / "config.json"
        if not cfg_path.is_file():
            continue
        cfg = json.loads(cfg_path.read_text())
        run_id = run_dir.name

        # check best_model before final_model, and on the same stem prefer compact .pt weights over .zip
        # because raw pytorch state dicts avoid colab numpy-2 vs local numpy-1 pickle issues and are git-tracked
        # (opposite of checkpoint.py's directory default, which checks .zip before .pt)
        zip_path = None
        pt_path = None
        for stem in ("best_model", "final_model"):
            z_cand = run_dir / f"{stem}.zip"
            p_cand = run_dir / f"{stem}.pt"
            if p_cand.is_file() or z_cand.is_file():
                pt_path = p_cand if p_cand.is_file() else None
                zip_path = z_cand if z_cand.is_file() else None
                break
        primary_path = pt_path if pt_path is not None else zip_path
        if primary_path is None:
            continue

        action_mode = cfg["action_mode"]
        obs_mode = cfg["obs_mode"]
        # easy_cave works as a quick probe env for all voxel modes because MCEnv pads grids with bedrock
        probe_env = MCEnv(
            map_name="easy_cave",
            mode="fast_sim",
            max_steps=100,
            action_mode=action_mode,
            obs_mode=obs_mode,
        )
        try:
            obs, _ = probe_env.reset(seed=seed)
            model_loaded = load_sb3_checkpoint(primary_path, env=probe_env, config=cfg, device="cpu")
            act_primary = predict_sb3_action(model_loaded, obs, deterministic=True)

            # verify every .zip and .pt file present in this folder reloads on cpu and check if paired files agree
            file_checks = {}
            for stem in ("best_model", "final_model"):
                z_p = run_dir / f"{stem}.zip"
                p_p = run_dir / f"{stem}.pt"
                if z_p.is_file():
                    mz = load_sb3_checkpoint(z_p, env=probe_env, config=cfg, device="cpu")
                    az = predict_sb3_action(mz, obs, deterministic=True)
                    file_checks[z_p.name] = {"ok": True, "action": az}
                if p_p.is_file():
                    mp = load_sb3_from_pt(p_p, env=probe_env, config=cfg, device="cpu")
                    ap = predict_sb3_action(mp, obs, deterministic=True)
                    file_checks[p_p.name] = {"ok": True, "action": ap}

            zip_ok = zip_path is not None and zip_path.name in file_checks
            pt_ok = pt_path is not None and pt_path.name in file_checks
            actions_match = (
                file_checks[zip_path.name]["action"] == file_checks[pt_path.name]["action"]
                if (zip_ok and pt_ok)
                else None
            )
        finally:
            probe_env.close()

        reload_checks.append(
            {
                "model_id": run_id,
                "zip_path": str(zip_path.relative_to(REPO_ROOT)) if zip_path is not None else None,
                "pt_path": str(pt_path.relative_to(REPO_ROOT)) if pt_path is not None else None,
                "zip_reload_ok": zip_ok,
                "pt_reload_ok": pt_ok,
                "actions_match": actions_match,
                "sample_action": act_primary,
                "all_files_verified": file_checks,
            }
        )

        meta_info = SB3_ABLATION_CONFIGS.get(run_id, {})
        display_name = meta_info.get(
            "display_name",
            cfg.get("display_name", f"SB3 PPO ({run_id})"),
        )
        entries.append(
            {
                "model_id": run_id,
                "display_name": display_name,
                "family": "SB3 PPO Multi-Cave",
                "training_regime": "Procedural in_dist (Multi-Cave)",
                "action_mode": action_mode,
                "obs_mode": obs_mode,
                "checkpoint": str(primary_path.relative_to(REPO_ROOT)),
                "backup_pt": str(pt_path.relative_to(REPO_ROOT)) if pt_path is not None else None,
                "is_stochastic": False,
                # bind m=model_loaded by value so each loop entry keeps its own model;
                # flip our stochastic flag into sb3's deterministic argument
                "make_predictor": lambda env, s, stoch=False, m=model_loaded: (
                    lambda o, i: predict_sb3_action(m, o, deterministic=not stoch)
                ),
            }
        )

    return entries, reload_checks


def _classify_deadlock_loop(tail_actions):
    """ Check if a timed-out episode got stuck repeating 1 action or alternating between 2 actions. """
    # in locally observed caves, a memoryless greedy policy can get trapped when a blocked action leaves
    # the local view unchanged; checking the final 12 actions catches 12 repeats or 6 full [a, b] cycles
    # (returns None for longer 3+ step cycles or general wandering)
    if len(tail_actions) < 12:
        return None
    tail = tail_actions[-12:]
    uniq = set(tail)
    if len(uniq) == 1:
        return f"1-step repeat ({tail[0]})"
    # compare every position against position 0 or 1 to verify an exact alternating a, b, a, b, ... pattern
    if len(uniq) == 2 and all(tail[i] == tail[i % 2] for i in range(len(tail))):
        return f"2-step cycle ({tail[0]},{tail[1]})"
    return None


@torch.no_grad()
def _eval_model_on_suite(entry, suite_name, caves, max_steps, seed, n_repeats=1, stochastic=False):
    """ Run greedy or stochastic evaluation with standard unscaled rewards across one cave suite. """
    # reset global torch and numpy seeds once per (model, suite) pair (not per episode) so stochastic
    # policy sampling is repeatable regardless of which other models ran beforehand
    torch.manual_seed(seed)
    np.random.seed(seed)

    # create one fast_sim env with standard unscaled eval rewards (no training shaping) and swap caves via reset()
    env = MCEnv(
        cave_map=caves[0],
        mode="fast_sim",
        max_steps=max_steps,
        action_mode=entry["action_mode"],
        obs_mode=entry["obs_mode"],
        step_penalty=-1.0,
        turn_penalty=-0.2,
        explore_bonus=0.0,
    )
    predict_fn = entry["make_predictor"](env, seed, stochastic)

    rewards = []
    steps_list = []
    success_steps = []
    diamonds_collected = []
    diamonds_total = []
    successes = []
    lava_deaths = []
    timeouts = []
    per_cave = []

    try:
        # increment ep_idx across both repeats and caves so every rollout gets a distinct reset seed
        ep_idx = 0
        for rep in range(n_repeats):
            for cave in caves:
                obs, info = env.reset(seed=seed + ep_idx, options={"cave_map": cave})
                ep_idx += 1
                ep_reward = 0.0
                steps = 0
                terminated = False
                truncated = False
                # keep a rolling 12-action window to check for stuck loops if this episode times out
                tail_actions = []
                while not (terminated or truncated):
                    action = int(predict_fn(obs, info))
                    tail_actions.append(action)
                    if len(tail_actions) > 12:
                        tail_actions.pop(0)
                    obs, reward, terminated, truncated, info = env.step(action)
                    ep_reward += float(reward)
                    steps += 1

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
                # collecting the final diamond on the exact last step is a win, not a timeout
                timeouts.append(int(truncated and not is_success))
                if is_success:
                    success_steps.append(steps)

                # save one per-cave record per unique cave (first repeat only) for demo picking and timeout checks
                if rep == 0:
                    is_timeout = bool(truncated and not is_success)
                    per_cave.append(
                        {
                            "cave_name": cave.name,
                            "shape": [int(cave.width), int(cave.height), int(cave.length)],
                            "total_diamonds": total_d,
                            "diamonds_collected": collected,
                            "is_success": is_success,
                            "in_lava": in_lava,
                            "timeout": is_timeout,
                            "deadlock_loop": _classify_deadlock_loop(tail_actions) if is_timeout else None,
                            "steps": steps,
                            "return": round(ep_reward, 3),
                        }
                    )
    finally:
        env.close()

    # micro-average diamonds_found_pct across all episodes (total collected / total available diamonds)
    total_possible = max(1, sum(diamonds_total))
    win_pct = 100.0 * float(np.mean(successes))
    diam_pct = 100.0 * float(sum(diamonds_collected) / total_possible)
    lava_pct = 100.0 * float(np.mean(lava_deaths))
    timeout_pct = 100.0 * float(np.mean(timeouts))

    # classify whether this evaluation tests the training map, unseen same-scale caves, or larger ood caves:
    # same_map applies only when a single-cave model is tested back on easy_cave; multi-cave models never saw
    # easy_cave or the held-out eval seeds (200000+), so those all count as zero-shot transfer
    if entry["family"] == "Baseline":
        eval_kind = "baseline"
        zs_rate = None
    elif entry["family"] == "Scratch Single-Cave" and suite_name == "easy_cave":
        eval_kind = "same_map"
        zs_rate = None
    elif suite_name in ("procedural_ood", "procedural_ood_xl"):
        eval_kind = "zero_shot_ood"
        zs_rate = round(win_pct, 2)
    else:
        eval_kind = "zero_shot_transfer"
        zs_rate = round(win_pct, 2)

    step_note = (
        "egocentric turns count as extra steps (-0.2/turn)"
        if entry["action_mode"] == "egocentric"
        else "cardinal single-step moves (-1.0/step)"
    )

    # protocol records deterministic (greedy) vs stochastic (sampled / 5% epsilon);
    # avg_steps_success uses None instead of NaN when there are 0 wins so strict JSON export succeeds
    row = {
        "model_id": entry["model_id"],
        "display_name": entry["display_name"],
        "family": entry["family"],
        "training_regime": entry["training_regime"],
        "action_mode": entry["action_mode"],
        "obs_mode": entry["obs_mode"],
        "protocol": "stochastic" if stochastic else "deterministic",
        "suite": suite_name,
        "evaluation_kind": eval_kind,
        "n_episodes": len(rewards),
        "max_steps": int(max_steps),
        "full_clear_win_pct": round(win_pct, 2),
        "diamonds_found_pct": round(diam_pct, 2),
        "avg_diamonds_collected": round(float(np.mean(diamonds_collected)), 3),
        "avg_total_diamonds": round(float(np.mean(diamonds_total)), 3),
        "lava_death_pct": round(lava_pct, 2),
        "timeout_pct": round(timeout_pct, 2),
        "zero_shot_transfer_rate": zs_rate,
        "avg_steps": round(float(np.mean(steps_list)), 2),
        "avg_steps_success": round(float(np.mean(success_steps)), 2) if success_steps else None,
        "avg_return": round(float(np.mean(rewards)), 2),
        "std_return": round(float(np.std(rewards)), 2),
        "step_note": step_note,
    }
    return row, per_cave


def _pick_flagship_model_id(rows):
    """ Pick our top egocentric SB3 PPO model ("flagship") for demos and timeout checks. """
    # rows contains deterministic evaluation results (one row per model_id and suite)
    ego_ids = sorted(
        {
            r["model_id"]
            for r in rows
            if r["family"] == "SB3 PPO Multi-Cave" and r["action_mode"] == "egocentric"
        }
    )
    if not ego_ids:
        # fallback when no egocentric sb3 run is present: pick the first alphabetical sb3 ppo model
        sb3_ids = sorted({r["model_id"] for r in rows if r["family"] == "SB3 PPO Multi-Cave"})
        return sb3_ids[0] if sb3_ids else None

    def _score(mid):
        # rank by combined in_dist + ood win rate, then combined diamonds found %, then lowest in_dist lava death %
        by_suite = {r["suite"]: r for r in rows if r["model_id"] == mid}
        in_d = by_suite.get("procedural_in_dist", {})
        ood = by_suite.get("procedural_ood", {})
        return (
            in_d.get("full_clear_win_pct", 0.0) + ood.get("full_clear_win_pct", 0.0),
            in_d.get("diamonds_found_pct", 0.0) + ood.get("diamonds_found_pct", 0.0),
            -in_d.get("lava_death_pct", 100.0),
        )

    return max(ego_ids, key=_score)


def _select_showcase_seeds(flagship_id, per_cave_records, in_dist_caves, ood_caves):
    """ Pick 5 unseen demo cave seeds (3 training-size, 2 larger) where the best model wins, favoring scratch failures. """
    if flagship_id is None:
        return []

    scratch_ids = ["scratch_dqn", "scratch_ppo", "scratch_a2c", "scratch_reinforce", "scratch_q_learning"]
    picks = []

    for tier, suite_name, caves, base_seed, want in (
        ("in_dist", "procedural_in_dist", in_dist_caves, EVAL_IN_DIST_SEED_START, 3),
        ("ood", "procedural_ood", ood_caves, EVAL_OOD_SEED_START, 2),
    ):
        flag_list = per_cave_records.get((flagship_id, suite_name), [])
        candidates = []
        for idx, cave in enumerate(caves):
            if idx >= len(flag_list):
                continue
            frec = flag_list[idx]
            # hard filter: only consider caves that our top model cleared completely
            if not frec["is_success"]:
                continue

            # count how many single-cave scratch models failed this exact cave (used to rank demos below)
            scratch_summary = {}
            n_scratch_fail = 0
            for sid in scratch_ids:
                slist = per_cave_records.get((sid, suite_name), [])
                if idx < len(slist):
                    srec = slist[idx]
                    status = (
                        "win"
                        if srec["is_success"]
                        else ("lava" if srec["in_lava"] else "timeout")
                    )
                    scratch_summary[sid] = {
                        "status": status,
                        "diamonds": srec["diamonds_collected"],
                        "steps": srec["steps"],
                    }
                    if not srec["is_success"]:
                        n_scratch_fail += 1

            # rank demo candidates by: (1) 2+ diamonds, (2) has both an elevated diamond and lava,
            # (3) more single-cave scratch failures, and (4) rollout length close to 30 (in_dist) or 48 (ood) steps
            steps = frec["steps"]
            ideal_len_penalty = abs(steps - (30 if tier == "in_dist" else 48))
            # block ids in cave.grid: 2 = lava, 3 = diamond_ore; y >= 2 checks elevated ledges above walkable ground level y=1
            has_elevated = bool(np.any(cave.grid[:, 2:, :] == 3))
            has_lava = bool(np.any(cave.grid == 2))
            score = (
                int(cave.total_diamonds >= 2),
                int(has_elevated and has_lava),
                n_scratch_fail,
                -ideal_len_penalty,
            )
            candidates.append(
                (
                    score,
                    {
                        "tier": tier,
                        # get_eval_caves generates sequential seeds from base_seed, so base_seed + idx recovers the seed
                        "cave_seed": int(base_seed + idx),
                        "cave_name": cave.name,
                        "shape": [int(cave.width), int(cave.height), int(cave.length)],
                        "total_diamonds": int(cave.total_diamonds),
                        "has_elevated_diamond": has_elevated,
                        "has_lava": has_lava,
                        "flagship_model_id": flagship_id,
                        "flagship_steps": int(steps),
                        "flagship_return": frec["return"],
                        "flagship_diamonds": int(frec["diamonds_collected"]),
                        "scratch_failures": int(n_scratch_fail),
                        "scratch_outcomes": scratch_summary,
                    },
                )
            )

        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, rec in candidates[:want]:
            picks.append(rec)

    return picks


def _summarize_deadlock_timeouts(flagship_id, per_cave_records):
    """ Count how many deterministic timeouts of our top model ended in stuck 1-step or 2-step loops. """
    if flagship_id is None:
        return {}
    audit = {}
    for suite_name in ("procedural_in_dist", "procedural_ood", "procedural_ood_xl"):
        recs = per_cave_records.get((flagship_id, suite_name), [])
        timeout_recs = [r for r in recs if r["timeout"]]
        loop_counts = {}
        n_loops = 0
        for r in timeout_recs:
            kind = r.get("deadlock_loop")
            if kind is not None:
                n_loops += 1
                loop_counts[kind] = loop_counts.get(kind, 0) + 1
        audit[suite_name] = {
            "total_caves": len(recs),
            "timeouts": len(timeout_recs),
            "fixed_point_loops": n_loops,
            # tracks caves where the agent already mined at least 1 diamond before timing out
            "partial_diamond_timeouts": sum(1 for r in timeout_recs if r["diamonds_collected"] > 0),
            "loop_breakdown": loop_counts,
        }
    return audit


def run_unified_evaluation(
    study_dir=STUDY_DIR,
    n_in_dist=50,
    n_ood=50,
    n_ood_xl=50,
    legacy_max_steps=100,
    in_dist_max_steps=200,
    ood_max_steps=350,
    ood_xl_max_steps=500,
    seed=50,
    include_stochastic=True,
    metadata_extra=None,
):
    """ Evaluate all baseline, scratch, and SB3 models across fixed, in_dist, OOD, and OOD-XL suites. """
    study_dir = Path(study_dir)
    study_dir.mkdir(parents=True, exist_ok=True)
    # single-threaded cpu avoids thread-contention overhead on tiny batch-size-1 rollouts
    torch.set_num_threads(1)

    in_dist_caves = get_eval_caves(tier="in_dist", n=n_in_dist)
    ood_caves = get_eval_caves(tier="ood", n=n_ood)
    ood_xl_caves = get_eval_caves(tier="ood_xl", n=n_ood_xl)

    # scale max_steps with cave size so larger unseen rooms have enough budget to mine all diamonds
    suites = [
        ("easy_cave", [get_cave_map("easy_cave")], legacy_max_steps),
        ("medium_cave", [get_cave_map("medium_cave")], legacy_max_steps),
        ("hard_cave", [get_cave_map("hard_cave")], legacy_max_steps),
        ("procedural_in_dist", in_dist_caves, in_dist_max_steps),
        ("procedural_ood", ood_caves, ood_max_steps),
        ("procedural_ood_xl", ood_xl_caves, ood_xl_max_steps),
    ]

    entries = _load_single_cave_scratch_models(seed=seed)
    proc_entries, reload_checks = _discover_trained_procedural_models(study_dir=study_dir, seed=seed)
    entries.extend(proc_entries)

    rows = []
    stoch_rows = []
    # per_cave_records keeps deterministic rollouts only (used for demo seed selection and timeout loop audits)
    per_cave_records = {}

    for entry in entries:
        for suite_name, caves, max_steps in suites:
            # repeat rule: on a single fixed cave, run 50 repeats for stochastic agents (random + q-learning tie breaks)
            # and 10 repeats for deterministic nns; on 50-cave procedural suites, 1 rollout per cave already gives 50 episodes
            if len(caves) == 1:
                n_rep = 50 if entry["is_stochastic"] else 10
            else:
                n_rep = 1
            row, per_cave = _eval_model_on_suite(
                entry,
                suite_name=suite_name,
                caves=caves,
                max_steps=max_steps,
                seed=seed,
                n_repeats=n_rep,
                stochastic=False,
            )
            rows.append(row)
            per_cave_records[(entry["model_id"], suite_name)] = per_cave
            print(
                f"[det]   {entry['model_id']:24} | {suite_name:18} | win={row['full_clear_win_pct']:5.1f}% | "
                f"diam={row['diamonds_found_pct']:5.1f}% | lava={row['lava_death_pct']:5.1f}% | "
                f"steps={row['avg_steps']:5.1f} | ret={row['avg_return']:6.1f}",
                flush=True,
            )

            if include_stochastic:
                # in stochastic mode every model samples actions, so fixed caves always run 50 repeats (matching evaluate.py)
                n_rep_stoch = 50 if len(caves) == 1 else 1
                s_row, _ = _eval_model_on_suite(
                    entry,
                    suite_name=suite_name,
                    caves=caves,
                    max_steps=max_steps,
                    seed=seed,
                    n_repeats=n_rep_stoch,
                    stochastic=True,
                )
                stoch_rows.append(s_row)
                print(
                    f"[stoch] {entry['model_id']:24} | {suite_name:18} | win={s_row['full_clear_win_pct']:5.1f}% | "
                    f"diam={s_row['diamonds_found_pct']:5.1f}% | lava={s_row['lava_death_pct']:5.1f}% | "
                    f"steps={s_row['avg_steps']:5.1f} | ret={s_row['avg_return']:6.1f}",
                    flush=True,
                )

    # pick our best egocentric sb3 model, select 5 demo seeds, and audit its deterministic timeout loops
    flagship_id = _pick_flagship_model_id(rows)
    showcase_seeds = _select_showcase_seeds(
        flagship_id=flagship_id,
        per_cave_records=per_cave_records,
        in_dist_caves=in_dist_caves,
        ood_caves=ood_caves,
    )
    timeout_audit = _summarize_deadlock_timeouts(flagship_id, per_cave_records)

    # write deterministic metrics to study_results.csv and optional stochastic metrics to study_results_stochastic.csv
    csv_path = study_dir / "study_results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    stoch_csv_path = None
    if stoch_rows:
        stoch_csv_path = study_dir / "study_results_stochastic.csv"
        with stoch_csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(stoch_rows[0].keys()))
            writer.writeheader()
            writer.writerows(stoch_rows)

    models_summary = [
        {
            "model_id": e["model_id"],
            "display_name": e["display_name"],
            "family": e["family"],
            "training_regime": e["training_regime"],
            "action_mode": e["action_mode"],
            "obs_mode": e["obs_mode"],
            "checkpoint": e["checkpoint"],
            "backup_pt": e.get("backup_pt"),
        }
        for e in entries
    ]

    # index per-run training_progress.csv files so notebooks and plotting scripts can find learning curves automatically
    progress_csvs = {
        p.parent.name: str(p.relative_to(REPO_ROOT))
        for p in sorted(study_dir.glob("*/training_progress.csv"))
    }

    report = {
        "settings": {
            "seed": int(seed),
            "include_stochastic": bool(include_stochastic),
            "canonical_eval_rewards": {
                "diamond_reward": 100.0,
                "lava_penalty": -100.0,
                "step_penalty": -1.0,
                "turn_penalty": -0.2,
                "explore_bonus": 0.0,
                "use_distance_bonus": False,
            },
            "suites": {
                "easy_cave": {"n_caves": 1, "max_steps": legacy_max_steps},
                "medium_cave": {"n_caves": 1, "max_steps": legacy_max_steps},
                "hard_cave": {"n_caves": 1, "max_steps": legacy_max_steps},
                "procedural_in_dist": {
                    "n_caves": n_in_dist,
                    "seed_start": EVAL_IN_DIST_SEED_START,
                    "seed_end": EVAL_IN_DIST_SEED_START + n_in_dist - 1,
                    "max_steps": in_dist_max_steps,
                },
                "procedural_ood": {
                    "n_caves": n_ood,
                    "seed_start": EVAL_OOD_SEED_START,
                    "seed_end": EVAL_OOD_SEED_START + n_ood - 1,
                    "max_steps": ood_max_steps,
                },
                "procedural_ood_xl": {
                    "n_caves": n_ood_xl,
                    "seed_start": EVAL_OOD_XL_SEED_START,
                    "seed_end": EVAL_OOD_XL_SEED_START + n_ood_xl - 1,
                    "max_steps": ood_xl_max_steps,
                },
            },
            "step_comparison_note": (
                "Egocentric agents spend extra steps turning 90 degrees (-0.2/turn) compared to "
                "cardinal single-step moves (-1.0/step), so avg_steps is reported alongside win rate "
                "and diamonds found percentage."
            ),
        },
        "flagship_model_id": flagship_id,
        "models": models_summary,
        "training_progress_csvs": progress_csvs,
        "reload_verification": reload_checks,
        "showcase_seeds": showcase_seeds,
        "flagship_timeout_audit": timeout_audit,
        "results": rows,
        "stochastic_results": stoch_rows,
    }
    if metadata_extra:
        report["run_metadata"] = metadata_extra

    # allow_nan=False enforces strict standard json so NaN/Infinity values cannot slip into saved reports
    json_path = study_dir / "study_results.json"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if stoch_csv_path is not None:
        print(f"Saved {csv_path}, {stoch_csv_path}, and {json_path}", flush=True)
    else:
        print(f"Saved {csv_path} and {json_path}", flush=True)
    return report


def run_sb3_ablation(
    config_names,
    study_dir=STUDY_DIR,
    timesteps_override=None,
    n_envs_override=None,
    ent_coef_override=None,
    eval_freq_override=None,
    seed=50,
    device="auto",
    dummy_vec=False,
):
    """ Train one or more named SB3 PPO setups from SB3_ABLATION_CONFIGS and save outputs under study_dir. """
    study_dir = Path(study_dir)
    summaries = {}
    for name in config_names:
        if name not in SB3_ABLATION_CONFIGS:
            raise ValueError(f"Unknown config {name!r}; expected one of {list(SB3_ABLATION_CONFIGS)}")
        spec = SB3_ABLATION_CONFIGS[name]
        # cli overrides let us run quick smoke tests or tune entropy/envs without editing SB3_ABLATION_CONFIGS;
        # train_sb3_ppo applies its own shaped training rewards (-0.4 step, +0.15 explore, 0.01 reward scale).
        # use_subproc=None lets train_sb3_ppo auto-pick multi-process SubprocVecEnv on 8+ cpu cores vs
        # single-process DummyVecEnv on smaller vms; --dummy-vec forces single-process DummyVecEnv
        cfg = train_sb3_ppo(
            run_name=name,
            save_dir=study_dir / name,
            action_mode=spec["action_mode"],
            obs_mode=spec["obs_mode"],
            total_timesteps=timesteps_override if timesteps_override is not None else spec["timesteps"],
            n_envs=n_envs_override if n_envs_override is not None else spec["n_envs"],
            n_steps=spec["n_steps"],
            batch_size=spec["batch_size"],
            n_epochs=spec["n_epochs"],
            learning_rate=spec["lr"],
            final_lr=spec["final_lr"],
            ent_coef=ent_coef_override if ent_coef_override is not None else spec["ent_coef"],
            eval_freq=eval_freq_override if eval_freq_override is not None else spec["eval_freq"],
            seed=seed,
            device=device,
            use_subproc=False if dummy_vec else None,
        )
        summaries[name] = cfg
    return summaries


def build_parser():
    """ Build CLI parser for baseline training, SB3 PPO setups, and multi-suite evaluation. """
    parser = argparse.ArgumentParser(description="Procedural 3D cave RL study runner")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dqn1 = sub.add_parser("train-dqn-single", help="Train a fallback custom DQN on fixed easy_cave")
    p_dqn1.add_argument("--seed", type=int, default=dqn_config.SEED, help="RNG seed for network and replay buffer")

    p_dqn_mc = sub.add_parser("train-dqn-multicave", help="Train custom DQN on random training-size procedural caves")
    p_dqn_mc.add_argument("--episodes", type=int, default=6000, help="Number of training episodes")
    p_dqn_mc.add_argument("--eval-every", type=int, default=500, help="Validate on held-out caves every N episodes")
    p_dqn_mc.add_argument("--seed", type=int, default=50, help="Base RNG seed")
    p_dqn_mc.add_argument("--device", default="auto", help="PyTorch device: auto, cpu, or cuda")

    p_sb3 = sub.add_parser("train-sb3", help="Train named SB3 PPO comparison setups on procedural caves")
    p_sb3.add_argument(
        "--configs",
        nargs="+",
        default=list(SB3_ABLATION_CONFIGS.keys()),
        help="List of config names from SB3_ABLATION_CONFIGS",
    )
    p_sb3.add_argument("--timesteps", type=int, default=None, help="Override total environment training steps")
    p_sb3.add_argument("--n-envs", type=int, default=None, help="Override number of parallel training envs")
    p_sb3.add_argument("--ent-coef", type=float, default=None, help="Override PPO entropy bonus coefficient")
    p_sb3.add_argument("--eval-freq", type=int, default=None, help="Override validation interval in env steps")
    p_sb3.add_argument("--seed", type=int, default=50, help="Base RNG seed")
    p_sb3.add_argument("--device", default="auto", help="PyTorch device: auto, cpu, or cuda")
    p_sb3.add_argument(
        "--dummy-vec",
        action="store_true",
        help="Force single-process DummyVecEnv instead of auto-selecting multi-process SubprocVecEnv",
    )

    p_eval = sub.add_parser("evaluate", help="Evaluate all saved models across fixed and procedural cave suites")
    p_eval.add_argument("--n-in-dist", type=int, default=50, help="Number of unseen training-size caves")
    p_eval.add_argument("--n-ood", type=int, default=50, help="Number of unseen larger OOD caves")
    p_eval.add_argument("--n-ood-xl", type=int, default=50, help="Number of unseen extra-large OOD-XL caves")
    p_eval.add_argument("--no-stochastic", action="store_true", help="Skip the stochastic evaluation pass")
    p_eval.add_argument("--seed", type=int, default=50, help="Base RNG seed for evaluation")

    return parser


def main():
    """ Parse CLI arguments and run the selected procedural study subcommand. """
    args = build_parser().parse_args()
    if args.command == "train-dqn-single":
        train_single_cave_dqn(seed=args.seed)
    elif args.command == "train-dqn-multicave":
        train_multicave_scratch_dqn(
            n_episodes=args.episodes,
            eval_every=args.eval_every,
            seed=args.seed,
            device=args.device,
        )
    elif args.command == "train-sb3":
        run_sb3_ablation(
            config_names=args.configs,
            timesteps_override=args.timesteps,
            n_envs_override=args.n_envs,
            ent_coef_override=args.ent_coef,
            eval_freq_override=args.eval_freq,
            seed=args.seed,
            device=args.device,
            dummy_vec=args.dummy_vec,
        )
    elif args.command == "evaluate":
        run_unified_evaluation(
            n_in_dist=args.n_in_dist,
            n_ood=args.n_ood,
            n_ood_xl=args.n_ood_xl,
            include_stochastic=not args.no_stochastic,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
