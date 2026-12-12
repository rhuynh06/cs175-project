# CS 175: Minecraft Agent to Find Diamonds

**Team:**
- Sarah Matsuura (`matsuus1@uci.edu`)
- Ryan Huynh (`huynhrd1@uci.edu`)
- Nickolas Yang (`yangnx@uci.edu`)

## Project Overview

This project trains reinforcement learning agents to navigate 3D Minecraft caves, avoid lava hazards, and mine diamond ore. We start with a 2D Gymnasium grid MVP (`src/mvp_environment.py`) and scale up to five from-scratch agents (Tabular Q-learning, DQN, REINFORCE, A2C, and PPO) trained and evaluated on three fixed 3D caves (`easy_cave`, `medium_cave`, and `hard_cave`). To move beyond single-map memorization, we extend the environment to multi-elevation procedural 3D caves and train a heading-rotated egocentric `7x5x7` 2.5D-CNN Stable-Baselines3 PPO agent for zero-shot generalization, verified live inside Minecraft 1.21 via CraftGround.

### 2D and 3D Demo Previews

<table>
  <tr>
    <td align="center" valign="top">
      <img src="demos/demo_2d_preview.gif" height="248" alt="2D Grid MVP Q-Learning Demo"><br>
      <sub><b>2D Grid MVP (Q-Learning)</b>: Seed 59 rollout reaching the diamond in 5 steps (return 9.6, 0 lava hits).</sub>
    </td>
    <td align="center" valign="top">
      <img src="demos/demo_3d_preview.gif" height="248" alt="Live 3D Minecraft 1.21 Flagship SB3 PPO Demo"><br>
      <sub><b>Live 3D Minecraft 1.21 (Flagship Egocentric SB3 PPO)</b>: Finish highlight (steps 19–25) on unseen procedural cave <code>#200033</code> (11x6x11), clearing 2/2 diamonds in 25 steps (0 lava hits) via CraftGround.</sub>
    </td>
  </tr>
</table>

Watch the full 720p H.264 first-person Minecraft 1.21 recordings in our [Google Drive 3D Demo Folder](https://drive.google.com/drive/folders/1EXONROrmXcMDJErIOP3tXzlNtt1PXMF3), or open `project.html` (exported from `project.ipynb`) for the full interactive walkthrough, training curves, cross-suite tables, and embedded 2D and 3D clips.

### Key Results

All headline numbers below come directly from `src/outputs/procedural_study/study_results.json` under canonical unshaped rewards (`+100` diamond, `-100` lava, `-1.0` move/mine, `-0.2` egocentric turn):

- **Fixed starter cave (`easy_cave`, deterministic):** All five from-scratch models (`Q-learning`, `DQN`, `REINFORCE`, `A2C`, `PPO`) achieve **100%** full-clear win rate and **0%** lava deaths in 8–12 steps, compared to **10%** win rate and **72%** lava deaths for the random baseline.
- **Fixed-cave zero-shot transfer (`medium_cave` and `hard_cave`):** Among `easy_cave`-trained scratch models, **A2C** (16 steps) and **PPO** (13 steps) transfer at **100%** to `medium_cave`, while all five single-cave scratch models score **0%** on 2-diamond `hard_cave` and **0–6%** on unseen procedural caves (`in_dist`).
- **Procedural zero-shot generalization (`sb3_c_ego_7x5x7`, Flagship Egocentric `7x5x7` 2.5D-CNN SB3 PPO):** Trained only on `in_dist` procedural caves (`9x6x9` to `12x7x12`) with global `(x, z)` coordinates removed, it achieves **100%** on all three fixed caves (`easy_cave`, `medium_cave`, `hard_cave`), **94% deterministic / 98% stochastic** on 50 unseen `in_dist` caves (**0%** lava deaths), **78% deterministic / 100% stochastic** on 50 larger `ood` caves (`14x7x14` to `16x8x16`), and **62% deterministic / 88% stochastic** on 50 extra-large `ood_xl` caves (`18x7x18` to `20x8x20`).
- **Greedy vs. stochastic POMDP behavior:** Across all 150 unseen procedural caves, **27 of 28** deterministic timeouts by the Flagship model are repeating fixed-point deadlocks (`2/3` in `in_dist`, `8/8` in `ood`, `17/17` in `ood_xl`); stochastic policy sampling breaks these local-view loops cleanly, lifting `ood` win rate from **78%** to **100%** with **0%** lava deaths and `ood_xl` from **62%** to **88%**.

---

## Requirements and Setup

Run all commands from the repository root. Choose the lightweight CPU setup for running `project.ipynb`, `fast_sim` training, and unit tests, or the full setup if you want live 3D Minecraft 1.21 rendering through CraftGround.

### 1. Fast Simulation and Notebook (`project.ipynb`, CPU-Only Linux/macOS, No Java Required)

`MCEnv(mode="fast_sim")`, `project.ipynb`, `src/procedural_study.py`, and `pytest` run locally with no Java or CraftGround installation required (`pygame` is only needed for the 2D MVP and `src/tests/test_mvp.py`):

```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install "numpy>=1.26,<2" torch -r requirements-colab.txt pygame jupyter nbconvert ipykernel
```

*Linux CPU-only tip:* To avoid downloading large CUDA wheels on CPU-only Linux machines, install CPU PyTorch first (`pip install torch --index-url https://download.pytorch.org/whl/cpu`) and then install the remaining packages (`pip install "numpy>=1.26,<2" -r requirements-colab.txt pygame jupyter nbconvert ipykernel`).

### 2. Full Setup with Live 3D Minecraft 1.21 (`CraftGround`, Python 3.11 + OpenJDK 21)

Live 3D Minecraft rendering requires **Python 3.11** (CraftGround 2.7.4 distributes prebuilt wheels for Python 3.10 and 3.11) and **OpenJDK 21** (required for Minecraft 1.21 Gradle builds). Make sure your repository folder path contains no spaces:

```sh
# macOS
export JAVA_HOME=$(/usr/libexec/java_home -v 21)

# Linux (Debian/Ubuntu OpenJDK 21 example)
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Environments (Ryan 2D + Nickolas 3D)

### 1. 2D Grid MVP (`src/mvp_environment.py`)

- NxN Gymnasium grid (`BaseEnv`, default `7x7`) with a guaranteed safe path from `(1, 1)` to a randomly placed diamond and two lava tiles.
- Observation: `(agent cell, diamond cell, lava1 cell, lava2 cell)` with 4 movement actions (`up`, `right`, `down`, `left`).
- Evaluation (`src/evaluate_2d.py`) compares the random baseline and saved 2D Q-learning agent on `EVAL_SEED` and displays a Pygame window.

### 2. Fixed 3D Cave Environment (`src/environment.py` and `src/cave_maps.py`)

- Bounded 3D cave layouts (`easy_cave` `7x4x7` with 1 diamond, `medium_cave` `10x4x10` with a lava trench and stone wall, `hard_cave` `12x4x12` with 2 diamonds and multiple lava pools and stone walls) using a 34-feature state vector (normalized `(x, y, z)`, `sin/cos(yaw)`, local `3x3x3` block cube, and diamond counts) and 6 discrete cardinal actions (`Move N/S/E/W`, `Jump`, `Mine` with iron pickaxe).
- `MCEnv(mode="fast_sim")`: Runs the 3D cave grid in pure NumPy for fast training, evaluation, and debugging.
- `MCEnv(mode="craftground")`: Compiles any cave layout into Minecraft 1.21 `/fill` and `/setblock` commands and runs inside live offline 3D Minecraft.

### 3. Procedural Multi-Elevation 3D Caves (`src/procedural_caves.py` and `src/environment.py`)

- Generates multi-elevation 3D caves with enclosed lava basins and deterministic 3D BFS solvability checks across disjoint seed splits: training (`0`–`99999`), held-out validation (`100000`+), and three 50-cave zero-shot evaluation suites: `in_dist` (`9x6x9` to `12x7x12`, 1–2 diamonds, seeds `200000`+), `ood` (`14x7x14` to `16x8x16`, 2–3 diamonds, seeds `300000`+), and `ood_xl` (`18x7x18` to `20x8x20`, 3–4 diamonds, seeds `400000`+).
- Supports local 3D voxel dictionary observations (`voxel_5x5x5` and `voxel_7x5x7`, spanning 5 vertical levels across 6 binary channels including a `VISITED` memory channel, plus 6 non-oracle local scalar features with global `(x, z)` coordinates removed) and 5 heading-relative egocentric actions (`Turn Left`, `Turn Right`, `Move Forward`, `Jump Forward`, `Mine Front`).

---

## Models and Training

Each custom fixed-cave and 2D MVP model folder under `src/models/` (`q_learning_2d`, `q_learning`, `dqn`, `policy_gradient`, `actor_critic`, and `ppo`) contains `agent.py`, `config.py`, and `train.py` and saves checkpoints and training CSVs to `src/outputs/`. The multi-cave procedural Stable-Baselines3 PPO package lives under `src/models/sb3_ppo/` and saves checkpoints and logs to `src/outputs/procedural_study/`.

```sh
# 2D MVP Q-learning + Pygame evaluation
python -m src.models.q_learning_2d.train
python -m src.evaluate_2d

# 3D cave smoke test (fast NumPy mode or live 3D Minecraft 1.21)
python -m src.test_craftground --mode fast_sim
python -m src.test_craftground --mode craftground

# Interactive OpenCV visual test for live 3D CraftGround
python -m src.craftground_test

# Train all 5 fixed-cave custom models and run configured evaluation
python -m src.models.q_learning.train && \
python -m src.models.dqn.train && \
python -m src.models.policy_gradient.train && \
python -m src.models.actor_critic.train && \
python -m src.models.ppo.train && \
python -m src.evaluate
```

### 3D Q-learning and DQN (Ryan)

```sh
# Q-learning
python -m src.models.q_learning.train
# Deep Q-Network (DQN)
python -m src.models.dqn.train
```

- **Q-learning:** Sparse Q-table over 34-feature observations, six action values per state, one table per cave. Bootstraps through timeouts (truncated) but not success/death (terminated).
- **DQN:** 34→64→64→6 MLP; training starts after 500 transitions, with 64-sample batches and target sync every 200 updates. Same timeout/terminal bootstrapping as Q-learning. Based on the [PyTorch DQN tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning).

Checkpoints and logs are stored under `src/outputs/`:

- `q_learning_easy_cave.npz`
- `q_learning_easy_cave.csv`
- `dqn_easy_cave.pt`
- `dqn_easy_cave.csv`

### Policy Gradient, A2C, PPO (Sarah)

```sh
# Policy Gradient (REINFORCE)
python -m src.models.policy_gradient.train
# Advantage Actor Critic (A2C)
python -m src.models.actor_critic.train
# Proximal Policy Optimization (PPO)
python -m src.models.ppo.train
```

- **Policy Gradient:**
  - The policy network (34→128→128→6) takes a 34-dimensional state input vector and passes it through 2 hidden layers with 128 hidden units (by default) and ReLU activation functions, and then through an output layer with Softmax for outputting the 6 action probabilities.
  - It takes longer, around 3000-5000, training episodes to learn a meaningful policy for our easy map.
  - Uses `torch.optim.Adam` (Adaptive Moment Estimation) optimizer.
  - Updates parameters after 1 episode during training.
  - Inspiration from: [GeeksforGeeks](https://www.geeksforgeeks.org/machine-learning/reinforce-algorithm/) and [Homework 2](https://github.com/xhxuciedu/CS175/blob/master/assignments/HW2_2026.ipynb) for base implementation.

- **A2C:**
  - The actor network (34→128→128→128→6) consists of 3 hidden layers with ReLU activation functions, except for the last layer, which uses Softmax for outputting the action probabilities. The input is a 34-dimensional vector representing the agent's observed state. Each hidden layer has 128 units (by default), and the output of the network is a 6-dimensional vector representing action probabilities.
  - The critic network (34→128→128→128→128→1) is the same as above, but it has 4 hidden layers, and it outputs 1 value (without using Softmax), representing the estimated value of being in the current state.
  - It takes about 1000 training episodes to learn a meaningful policy for our easy map.
  - Uses `torch.optim.RMSprop` (Root Mean Square Propagation) optimizer for both Actor and Critic networks.
  - Updates parameters after each step during training.
  - Inspiration from: [GeeksforGeeks](https://www.geeksforgeeks.org/machine-learning/actor-critic-algorithm-in-reinforcement-learning/) and [HuggingFace](https://huggingface.co/blog/deep-rl-a2c) for base implementation, [Gymnasium](https://gymnasium.farama.org/v1.1.1/tutorials/gymnasium_basics/vector_envs_tutorial/) and [Medium article](https://shivang-ahd.medium.com/advantage-actor-critic-a2c-understanding-the-magic-of-reinforcement-learning-3515fce988a4) for learning about entropy.

- **PPO:**
  - The actor (34→128→128→6) and critic (34→128→128→1) networks share the same hidden layers, except for the output layer, which has its own head for the actor and another separate head for the critic. The shared layers use ReLU activation, and the actor's output layer uses Softmax, and the critic's output layer is a linear combination of the previous hidden layer.
  - It takes at least 5000 training episodes to learn a meaningful policy for our easy map.
  - Uses `torch.optim.Adam` (Adaptive Moment Estimation) optimizer.
  - Updates parameters after each rollout, which is done in batches of 64 rollout steps, and the whole update process is repeated for 4 epochs.
  - Inspiration from: [GeeksforGeeks](https://www.geeksforgeeks.org/machine-learning/a-brief-introduction-to-proximal-policy-optimization/), [HuggingFace](https://huggingface.co/blog/deep-rl-ppo), [OpenAI Pseudocode](https://spinningup.openai.com/en/latest/algorithms/ppo.html#pseudocode), and this [Medium article](https://medium.com/analytics-vidhya/coding-ppo-from-scratch-with-pytorch-part-1-4-613dfc1b14c8).

Similarly, weights and logs are stored under `src/outputs/`:

- Weights:
  - `actor.npz`
  - `critic.npz`
  - `reinforce.npz`
  - `ppo.npz`
- Logs:
  - `a2c_training.csv`
  - `reinforce_training.csv`
  - `ppo_training.csv`

### Procedural 3D Zero-Shot Generalization (Nickolas)

To evaluate zero-shot transfer beyond fixed layouts, `src/procedural_caves.py` generates solvable multi-elevation 3D caves (`in_dist`, `ood`, and `ood_xl`), and `src/models/sb3_ppo/` pairs a custom PyTorch `Voxel25DExtractor` (3-layer 2D CNN over heading-rotated `5x5x5` or `7x5x7` local 3D voxels with a `VISITED` channel, fused with a 6-feature local scalar MLP) with Stable-Baselines3 PPO. The controlled ablation suite in `src/procedural_study.py` trains six multi-cave models on `in_dist` caves: a multi-cave scratch DQN baseline (`dqn_multicave`) plus five SB3 PPO configurations spanning cardinal legacy 34-dim (`sb3_a_cardinal_legacy`), cardinal `5x5x5`/`7x5x7` 2.5D-CNN (`sb3_b_cardinal_5x5x5`, `sb3_b_cardinal_7x5x7`), and heading-rotated egocentric `5x5x5`/`7x5x7` 2.5D-CNN (`sb3_c_ego_5x5x5`, `sb3_c_ego_7x5x7`).

```sh
# Train multi-cave scratch DQN on procedural in_dist caves
python -m src.procedural_study train-dqn-multicave

# Train SB3 PPO ablation configurations (e.g., Flagship egocentric 7x5x7)
python -m src.procedural_study train-sb3 --configs sb3_c_ego_7x5x7

# Evaluate all 12 models across all 6 cave suites (deterministic + stochastic)
python -m src.procedural_study evaluate

# Generate white-background pipeline, learning-curve, comparison, and scaling figures
python -m src.plot_procedural_study

# Render live 720p H.264 Minecraft 1.21 CraftGround demos with HUD and minimap (requires Java 21)
python -m src.render_3d_demos --smoke
python -m src.render_3d_demos --render-all
```

Full 720p H.264 CraftGround showcase clips (fixed caves, unseen `in_dist` and `ood` caves, multi-cave comparisons, and a 4x4 16-cave mosaic) are hosted in the [Google Drive 3D Demo Folder](https://drive.google.com/drive/folders/1EXONROrmXcMDJErIOP3tXzlNtt1PXMF3).

---

## Model Evaluation and Tests

We provide three evaluation entrypoints and an offline test suite:

```sh
# 1. Fixed-cave configured evaluation (300 episodes on easy_cave via run_configured())
python -m src.evaluate

# 2. Full 12-model x 6-suite evaluation (deterministic + stochastic protocols)
python -m src.procedural_study evaluate

# 3. Unit and integration tests (18 tests, no Java or CraftGround required)
pytest -v
```

- **`python -m src.evaluate` (`run_configured()`):** Evaluates each available fixed-cave checkpoint using its own `config.py` settings (`easy_cave`, `50` episodes each, plus one shared `Random` baseline = **300 episodes total** in `fast_sim` greedy mode by default) and saves `src/outputs/evaluation_all_caves.json` and `src/outputs/evaluation_all_caves.csv`. Missing checkpoints are skipped with printed filenames; A2C requires both `actor.npz` and `critic.npz`.
- **Full 3-cave fixed-map suite (`run_suite()` in `project.ipynb`):** Evaluates all 6 fixed-cave agents (`Random`, `Q-learning`, `DQN`, `REINFORCE`, `A2C`, `PPO`) across all 3 fixed caves (`easy_cave`, `medium_cave`, `hard_cave`) for 50 episodes per pair (**900 episodes total**), supporting both `protocol="greedy"` and `protocol="stochastic"`.
- **`python -m src.procedural_study evaluate`:** Evaluates all 12 models across all 6 cave suites (`easy_cave`, `medium_cave`, `hard_cave`, `procedural_in_dist`, `procedural_ood`, `procedural_ood_xl`) under both deterministic and stochastic protocols, writing `study_results.json`, `study_results.csv`, and `study_results_stochastic.csv` under `src/outputs/procedural_study/`.
- **`pytest -v`:** Runs all **18 tests** across `src/tests/` covering the 2D MVP, 3D fixed cave maps, procedural solvability and lava-basin enclosure, egocentric rotational invariance, CraftGround parity guards, and video recording with no Java or CraftGround required (`pygame` is used for `test_mvp.py`).

---

## Running on Google Colab (Nickolas)

For GPU training in `fast_sim` mode (no Java or CraftGround needed), install `requirements-colab.txt` and open `src/colab_train.ipynb` in Google Colab, or run from the terminal with `google-colab-cli` (after a one-time `colab whoami` login). The helper defaults to a `T4` GPU (use `--gpu L4` for heavier runs) and syncs local `src/` edits and `src/outputs/` artifacts automatically:

```sh
python -m src.colab_runner up --gpu T4
python -m src.colab_runner run --module src.models.dqn.train
python -m src.colab_runner stop
```

Pass `--ephemeral` to `run` to stop the VM automatically when a job finishes, or `--drive-dir <folder>` to back up `src/outputs/` to Google Drive.

---

## File Description

- `README.md`: Project overview, demo previews, setup and run instructions, results, and file descriptions.
- `project.ipynb`: Interactive notebook demonstrating the 2D MVP, fixed-cave agents, evaluation suites, embedded demos, and procedural 3D zero-shot study.
- `project.html`: Standalone executed HTML export of `project.ipynb` with embedded flowchart, plots, and demo videos.
- `IndividualContribution_matsuus1.pdf`: Sarah's individual contribution file.
- `IndividualContribution_huynhrd1.pdf`: Ryan's individual contribution file.
- `IndividualContribution_yangnx.pdf`: Nickolas's individual contribution file.
- `flowchart.png`: Diagram of the reinforcement learning pipeline.
- `requirements.txt`: Full pinned package list for Python 3.11 and live 3D Minecraft 1.21 (`CraftGround`) runs.
- `requirements-colab.txt`: Lightweight package list for `fast_sim` RL training on Google Colab GPUs or CPU-only Linux without Java.
- `pytest.ini`: Configuration file for pytest (`testpaths` and `pythonpath`).
- `.gitignore`: Specifies which files and folders Git ignores.
- **demos/**
  - `success.mp4`: Recorded 2D MVP Q-learning rollout finding the diamond on seed 59.
  - `stuck.mp4`: Recorded 2D MVP Q-learning rollout showing a timeout loop on seed 59.
  - `lava.mp4`: Recorded 2D MVP Q-learning rollout ending in lava on seed 59.
  - `demo_2d_preview.gif`: Animated 2D Q-learning preview GIF generated from `demos/success.mp4` for `README.md`.
  - `demo_3d_preview.gif`: Animated 3D CraftGround Minecraft 1.21 preview GIF of the Flagship SB3 PPO agent on unseen procedural cave `#200033` for `README.md`.
  - `flagship_3d_preview.mp4`: Compact H.264 live Minecraft 1.21 rollout of the Flagship SB3 PPO agent on unseen procedural cave `#200033` embedded in `project.ipynb` and `project.html`.
- **src/**
  - `__init__.py`: Empty file marking `src/` as a Python package.
  - `cave_maps.py`: Defines fixed 3D cave layouts, block types, and Minecraft `/fill` and `/setblock` world-building commands.
  - `procedural_caves.py`: Generates multi-elevation procedural 3D caves with enclosed lava basins and 3D BFS solvability checks.
  - `environment.py`: Provides the shared 3D Gymnasium cave environment (`MCEnv`) in `fast_sim` or live `craftground` mode with cardinal/egocentric actions and legacy/voxel observations.
  - `mvp_environment.py`: 2D Gymnasium cave grid (`BaseEnv`) with randomized diamonds and lava, a safe path, and Pygame rendering.
  - `evaluate.py`: Shared 3D evaluation utilities (`evaluate_agent`, `run_suite`, `run_configured`, `record_video`, and Pygame/OpenCV viewers).
  - `evaluate_2d.py`: Evaluates 2D cave agents (Random and Q-learning) with a Pygame grid window.
  - `procedural_study.py`: Runs multi-cave DQN and SB3 PPO ablation training plus unified 12-model deterministic and stochastic evaluation across all 6 cave suites.
  - `procedural_study.ipynb`: Loads saved procedural study checkpoints and outputs to display cross-suite tables, learning curves, and a rollout.
  - `plot_procedural_study.py`: Generates white-background pipeline, learning-curve, zero-shot comparison, and cave-size scaling figures.
  - `render_3d_demos.py`: Records 720p H.264 live Minecraft 1.21 CraftGround showcase videos with a HUD and top-down minimap overlay.
  - `test_craftground.py`: CLI smoke test verifying `MCEnv` Gymnasium API checks and a scripted diamond-mining path in `--mode fast_sim` or `--mode craftground`.
  - `craftground_test.py`: Interactive OpenCV visual test script that boots live Minecraft 1.21 in CraftGround and streams first-person RGB frames with raw `no_op_v2` actions.
  - `colab_runner.py`: CLI helper to sync local code, run `fast_sim` training on Google Colab GPUs, and download `src/outputs/`.
  - `colab_train.ipynb`: Colab notebook for running GPU `fast_sim` training (DQN and SB3 PPO) in the browser.
  - `craftground_quickstart.ipynb`: Exploratory notebook verifying the 3D cave maps (`src/cave_maps.py`) and `MCEnv` wrapper (`src/environment.py`) before plugging in RL models.
  - **models/**
    - `__init__.py`: Exports the agent and network classes for convenient imports.
    - `random_agent.py`: Random-action baseline with a seeded random generator.
    - **actor_critic/**, **dqn/**, **policy_gradient/**, **ppo/**, **q_learning/**, **q_learning_2d/** (each contains these three files)
      - `agent.py`: Contains the agent class (e.g., `A2C`, `DQN`, `PG`, `PPOAgent`, `QLearningAgent`) and network or helper classes (e.g., `ReplayBuffer`, `QNetwork`, `PolicyNetwork`).
      - `config.py`: Contains the agent's hyperparameters (e.g., `MAX_STEPS`, `TRAIN_EPISODES`, `LR`, `GAMMA`, `ENTROPY_COEF`).
      - `train.py`: Trains the agent and saves outputs and weights to `src/outputs/`.
    - **sb3_ppo/**
      - `__init__.py`: Exports the 2.5D-CNN extractor, checkpoint helpers, and SB3 PPO training entrypoint.
      - `extractor.py`: Custom PyTorch `Voxel25DExtractor` (3-layer Conv2d over local 3D voxels fused with a 6-feature scalar MLP).
      - `checkpoint.py`: Builds, saves, and cross-NumPy reloads SB3 PPO `.zip` and compact `.pt` weights.
      - `train.py`: Vectorized `SubprocVecEnv` Stable-Baselines3 PPO trainer with held-out procedural validation.
  - **outputs/**
    - `q_learning_easy_cave.npz`: Trained 3D Q-table and cave metadata.
    - `dqn_easy_cave.pt`: Trained 3D DQN weights, architecture, and cave metadata.
    - `reinforce.npz`: Trained REINFORCE policy weights and cave metadata.
    - `reinforce1.npz`, `reinforce2.npz`: Additional saved REINFORCE policy checkpoints from earlier training runs.
    - `actor.npz`, `critic.npz`: Trained A2C actor and critic weights with cave metadata.
    - `ppo.npz`: Trained custom PPO actor-critic weights and cave metadata.
    - `ppo.pt`: Additional PyTorch checkpoint saved from custom PPO experimentation.
    - `q_learning_easy_cave.csv`, `dqn_easy_cave.csv`: Per-episode Q-learning and DQN training metrics.
    - `reinforce_training.csv`, `a2c_training.csv`, `ppo_training.csv`: Per-episode policy-gradient, actor-critic, and PPO training metrics.
    - `evaluation_all_caves.json`: Fixed-cave evaluation settings, checkpoint SHA-256 hashes, and metrics.
    - `evaluation_all_caves.csv`: Fixed-cave evaluation metrics in tabular form, one row per agent/cave pair.
    - **procedural_study/**
      - `study_results.json`: Full 12-model cross-suite evaluation metrics (deterministic and stochastic), reload verification, showcase seeds, and timeout deadlock audit.
      - `study_results.csv`: Deterministic 12-model cross-suite evaluation results in tabular form.
      - `study_results_stochastic.csv`: Stochastic 12-model cross-suite evaluation results in tabular form.
      - **dqn_multicave/**, **sb3_a_cardinal_legacy/**, **sb3_b_cardinal_5x5x5/**, **sb3_b_cardinal_7x5x7/**, **sb3_c_ego_5x5x5/**, **sb3_c_ego_7x5x7/** (each contains `best_model.pt`, `config.json`, and `training_progress.csv` for the multi-cave zero-shot study).
  - **utils/**
    - `policies.py`: Helper functions for greedy and epsilon-greedy action selection.
    - `training_utils.py`: `cave_metadata` function returning a formatted cave metadata dictionary and `TrainingLog` class for recording training progress.
  - **tests/**
    - `test_env_and_templates.py`: Tests 3D cave maps, environment behavior, map solvability, and agent initialization.
    - `test_mvp.py`: Tests the 2D environment, repeatable safe layouts, episode endings, and Q-learning updates.
    - `test_procedural_and_ego.py`: Tests procedural cave solvability, lava enclosure, egocentric rotational invariance, CraftGround parity guards, and video recording.
