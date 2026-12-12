# helpers to build, save, and reload stable-baselines3 PPO models between colab and local machines.
# colab runs python 3.13 / numpy 2 while our local env uses python 3.11 / numpy 1, and sb3 .zip archives
# pickle python objects and numpy spaces, so every save writes both the full .zip and a portable fallback
# of raw pytorch policy weights (.pt state_dict), plus config.json when provided.

import json
from pathlib import Path

import torch
from stable_baselines3 import PPO

from src.models.sb3_ppo.extractor import Voxel25DExtractor


def make_policy_kwargs(obs_mode, features_dim=256, net_arch=None):
    """ Build SB3 policy_kwargs matching either the flat 34-float vector or dict voxel observations. """
    # separate actor ("pi") and critic ("vf") heads, each with two 128-unit hidden layers after feature extraction
    if net_arch is None:
        net_arch = {"pi": [128, 128], "vf": [128, 128]}

    # legacy mode is a flat 34-float vector so sb3's default flatten extractor is enough
    if obs_mode == "legacy":
        return {"net_arch": net_arch}

    # voxel_5x5x5 and voxel_7x5x7 return dict observations {"voxels", "scalars"} that use our custom 2.5d-cnn
    return {
        "features_extractor_class": Voxel25DExtractor,
        "features_extractor_kwargs": {"features_dim": int(features_dim)},
        "net_arch": net_arch,
    }


def policy_name_for_obs_mode(obs_mode):
    """ Return the SB3 policy class name for the given observation mode. """
    # MlpPolicy takes a single flat 1d vector; MultiInputPolicy handles a dict with multiple named inputs
    return "MlpPolicy" if obs_mode == "legacy" else "MultiInputPolicy"


def build_ppo_model(
    env,
    obs_mode="voxel_7x5x7",
    learning_rate=3e-4,
    n_steps=512,
    batch_size=512,
    n_epochs=4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.02,
    vf_coef=0.5,
    max_grad_norm=0.5,
    features_dim=256,
    net_arch=None,
    device="auto",
    seed=50,
    verbose=1,
):
    """ Build an SB3 PPO model with the matching policy network and PPO hyperparameters. """
    policy_name = policy_name_for_obs_mode(obs_mode)
    policy_kwargs = make_policy_kwargs(obs_mode, features_dim=features_dim, net_arch=net_arch)

    # core ppo knobs: rollout steps per env (n_steps), gae smoothing (gae_lambda), ratio clip (clip_range),
    # entropy bonus weight (ent_coef), critic loss weight (vf_coef), and gradient clipping (max_grad_norm)
    # note: train_sb3_ppo passes its own overrides (like n_steps=128, ent_coef=0.03, verbose=0)
    return PPO(
        policy=policy_name,
        env=env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        policy_kwargs=policy_kwargs,
        device=device,
        seed=seed,
        verbose=verbose,
    )


def save_sb3_checkpoint(model, save_dir, name="best_model", config=None):
    """ Save an SB3 .zip archive, raw PyTorch policy .pt weights, and optional config.json. """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    zip_path = save_dir / f"{name}.zip"
    pt_path = save_dir / f"{name}.pt"

    # write both the full sb3 .zip (weights, optimizer, metadata) and compact raw pytorch weights (.pt state_dict)
    # sb3 keeps the .zip extension if it is already present on the path
    model.save(str(zip_path))
    torch.save(model.policy.state_dict(), pt_path)

    # save architecture metadata as plain json so load_sb3_from_pt knows how to rebuild the network later
    if config is not None:
        config_path = save_dir / "config.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n")

    return {"zip_path": zip_path, "pt_path": pt_path}


def _resolve_config(checkpoint_path, config=None):
    """ Load config.json next to a checkpoint file or inside a run folder if no config dict was passed. """
    if config is not None:
        return dict(config)
    path = Path(checkpoint_path)
    # callers can pass either a run directory (run_dir/) or a specific file (run_dir/best_model.pt)
    cfg_path = (path / "config.json") if path.is_dir() else (path.parent / "config.json")
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text())
    return None


def load_sb3_from_pt(pt_path, env, config=None, device="cpu"):
    """ Rebuild an empty SB3 PPO model from config.json and load raw PyTorch .pt weights into it. """
    pt_path = Path(pt_path)
    cfg = _resolve_config(pt_path, config=config)
    if cfg is None:
        raise FileNotFoundError(f"config.json is required alongside {pt_path}")

    # a .pt file only stores weight tensors (not the model architecture or config), so rebuild a fresh model
    # training-only defaults like n_steps or lr do not affect inference weights
    model = build_ppo_model(
        env=env,
        obs_mode=cfg["obs_mode"],
        features_dim=int(cfg.get("features_dim", 256)),
        net_arch=cfg.get("net_arch"),
        device=device,
        seed=int(cfg.get("seed", 50)),
        verbose=0,
    )
    # load tensors onto the target device (e.g. gpu checkpoint onto local cpu) with weights_only=True for safety
    state_dict = torch.load(pt_path, map_location=device, weights_only=True)
    model.policy.load_state_dict(state_dict)
    # switch policy to eval/inference mode (same as pytorch .eval())
    model.policy.set_training_mode(False)
    return model


def load_sb3_checkpoint(checkpoint_path, env, config=None, device="cpu"):
    """ Load a trained SB3 PPO .zip or .pt checkpoint for evaluation across Python and NumPy versions. """
    path = Path(checkpoint_path)
    cfg = _resolve_config(path, config=config)

    # if given a run directory, prefer .zip checkpoints (best then final) before .pt fallbacks (best then final)
    if path.is_dir():
        if (path / "best_model.zip").is_file():
            path = path / "best_model.zip"
        elif (path / "final_model.zip").is_file():
            path = path / "final_model.zip"
        elif (path / "best_model.pt").is_file():
            path = path / "best_model.pt"
        elif (path / "final_model.pt").is_file():
            path = path / "final_model.pt"
        else:
            raise FileNotFoundError(f"No SB3 checkpoint found in {path}")

    # route raw pytorch .pt checkpoints straight to the config-based rebuilder
    if path.suffix == ".pt":
        return load_sb3_from_pt(path, env=env, config=cfg, device=device)

    # sb3 .zip files store gym spaces, buffers, and schedules (sb3 wraps lr and clip_range as callables of
    # progress_remaining) using python pickle, which crashes when moving from colab (python 3.13 / numpy 2)
    # to local (python 3.11 / numpy 1); override them with fresh local/dummy values here (for eval only)
    custom_objects = {
        "observation_space": env.observation_space,
        "action_space": env.action_space,
        "_last_obs": None,
        "_last_episode_starts": None,
        "ep_info_buffer": None,
        "ep_success_buffer": None,
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.2,
    }
    # also rebuild policy_kwargs from config.json when available so sb3 does not unpickle Voxel25DExtractor settings
    if cfg is not None:
        custom_objects["policy_kwargs"] = make_policy_kwargs(
            cfg["obs_mode"],
            features_dim=int(cfg.get("features_dim", 256)),
            net_arch=cfg.get("net_arch"),
        )

    model = PPO.load(str(path), env=env, device=device, custom_objects=custom_objects)
    # switch policy to eval/inference mode before running episodes
    model.policy.set_training_mode(False)
    return model


def predict_sb3_action(model, obs, deterministic=True):
    """ Predict one discrete integer action from a loaded SB3 PPO model. """
    # deterministic=True picks the highest-probability action (greedy); False samples from the action distribution
    # the second return value is recurrent hidden state (unused for non-rnn policies)
    action, _ = model.predict(obs, deterministic=deterministic)
    return int(action)
