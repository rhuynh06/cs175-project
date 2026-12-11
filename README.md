# CS 175: Minecraft Agent to Find Diamonds

Team:
- Sarah Matsuura (`matsuus1@uci.edu`)
- Ryan Huynh (`huynhrd1@uci.edu`)
- Nickolas Yang (`yangnx@uci.edu`)

## File Description

- `README.md`: project overview, file descriptions, setup, and run instructions
- `project.ipynb`: notebook that demonstrates our project
- `project.html`: html version of project.ipynb with outputs
- `IndividualContribution_matsuus1`: Sarah's individual contribution file
- `IndividualContribution_huynhrd1`: Ryan's individual contribution file
- `IndividualContribution_yangnx`: Nickolas' individual contribution file
- `flowchart.png`: diagram of the reinforcement learning pipeline
- `requirements.txt`: lists all external packages and specific versions needed for the code to run
- `requirements-colab.txt`: lightweight packages for running fast_sim RL training on Google Colab GPUs
- `pytest.ini`: configuration file for the pytest
- `.gitignore`: specifies which files and folders Git should ignore and not track
- **src/**
  - `__init__.py`: empty file used to mark src/ as a Python package
  - `cave_maps.py`: defines cave layouts, block types, and Minecraft world-building commands.
  - `environment.py`: provides the shared 3D Gymnasium cave environment in fast simulation or CraftGround mode.
  - `mvp_environment.py`: 2D Gymnasium cave grid with randomized diamonds and lava, a safe path, and Pygame rendering (for proposal)
  - `evaluate.py`: evaluates all agents on every cave
  - `evaluate_2d.py`: evaluate 2D cave agents (random and q-learning) with Pygame grid
  - `test_craftground.py`: quick smoke test script to verify MCEnv works in both fast_sim (numpy) and live 3D craftground modes
  - `craftground_test.py`: testing CraftGround visual
  - `colab_runner.py`: CLI helper to sync local code, run fast_sim training on Google Colab GPUs, and download src/outputs/
  - `colab_train.ipynb`: Colab notebook for running GPU fast_sim training (DQN and SB3 PPO) in the browser
  - `craftground_quickstart.ipynb`: notebook testing out our 3D cave maps (src/cave_maps.py) and MCEnv wrapper (src/environment.py) before plugging in the RL models
  - **models/**
    - `__init__.py`: exports the agent and network classes for convenient imports.
    - `random_agent.py`: random-action baseline with a seeded random generator.
    - **actor_critic/**, **dqn/**, **policy_gradient/**, **ppo/**, **q_learning/**, **q_learning_2d/** (each contains these three files)
      - `agent.py`: contains agent's encapsulating class (e.g.: A2C, DQN, PG, PPOAgent, QLearningAgent) and network / helper classes (e.g.: ReplayBuffer, QNetwork, PolicyNetwork)
      - `config.py`: contains agent's hyperparameters (e.g.: MAX_STEPS, TRAIN_EPISODES, LR, GAMMA, ENTROPY_COEF, etc...)
      - `train.py`: executing this trains the agent and saves outputs / weights to src/outputs
  - **outputs/**
    - `q_learning_easy_cave.npz`: trained Q-table and cave metadata.
    - `dqn_easy_cave.pt`: trained DQN weights, architecture, and cave metadata.
    - `reinforce.npz`: trained REINFORCE policy weights and cave metadata.
    - `actor.npz`, `critic.npz`: trained A2C actor and critic weights with cave metadata.
    - `ppo.npz`: trained PPO actor-critic weights and cave metadata.
    - `q_learning_easy_cave.csv`, `dqn_easy_cave.csv`: per-episode Q-learning and DQN training metrics.
    - `reinforce_training.csv`, `a2c_training.csv`, `ppo_training.csv`: per-episode policy-gradient and actor-critic training metrics.
    - `evaluation_all_caves.json`: evaluation settings, checkpoint hashes, and metrics for all agent/cave pairs.
    - `evaluation_all_caves.csv`: evaluation metrics in tabular form, one row per agent/cave pair.
  - **utils/**
    - `policies.py`: helper functions greedy policy and epsilon-greedy policy
    - `training_utils.py`: has cave_metadata function to return a formatted dictionary of metadata, TrainingLog class to record training progress
  - **tests/**
    - `test_env_and_templates.py`: tests 3D cave maps, environment behavior, map solvability, and agent initialization
    - `test_mvp.py`: tests the 2D environment, repeatable safe layouts, episode endings, and Q-learning updates (for proposal)

## Requirements

-  Python 3.11
-  Java 21 (only for live Minecraft/CraftGround runs)

## Setup

Run commands from the project root using **Python 3.11** and **Java 21** (OpenJDK 21 is needed for CraftGround's Minecraft 1.21 build; make sure your repo folder path has no spaces):

```sh
export JAVA_HOME=$(/usr/libexec/java_home -v 21)   # macOS
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Environments (Nickolas + Ryan)

### 1. 2D Grid MVP (`src/mvp_environment.py`)
- NxN Gymnasium grid (`BaseEnv`) with a guaranteed safe path from `(1, 1)` to a randomly placed diamond and two lava tiles.
- Observation: `(agent cell, diamond cell, lava1 cell, lava2 cell)`.
- Evaluation compares random and saved Q-learning agents on `EVAL_SEED` and displays a Pygame window.

### 2. 3D Cave Environment (`src/environment.py` and `src/cave_maps.py`)
- Bounded 3D cave layouts (`easy_cave`, `medium_cave`, `hard_cave`) with a 34-feature state vector (normalized `(x, y, z)`, `sin/cos(yaw)`, local `3x3x3` block cube, and diamond counts) and 6 discrete actions (`Move N/S/E/W`, `Jump`, `Mine` with iron pickaxe).
- `MCEnv(mode="fast_sim")`: runs the 3D cave grid in NumPy for fast training and algorithm testing.
- `MCEnv(mode="craftground")`: compiles the cave map into Minecraft 1.21 `/fill` and `/setblock` commands and runs inside live 3D Minecraft offline.

## Running Training, Evaluation, and Tests

- Each model has its own folder under `src/models/` (`agent.py`, `config.py`, `train.py`) and saves outputs to `src/outputs/`.

```sh
# 2D MVP Q-learning + Pygame evaluation
python -m src.models.q_learning_2d.train
python -m src.evaluate_2d

# 3D cave smoke test (fast numpy mode or live 3D Minecraft)
python -m src.test_craftground --mode fast_sim
python -m src.test_craftground --mode craftground

# Interactive OpenCV window for live 3D CraftGround
python -m src.craftground_test

# Unit tests
pytest -v

# Train all
python -m src.models.q_learning.train && \
python -m src.models.dqn.train && \
python -m src.models.policy_gradient.train && \
python -m src.models.actor_critic.train && \
python -m src.models.ppo.train && \
python -m src.evaluate
```

## 3D Q-learning and DQN (Ryan)

```sh
# Q-learning
python -m src.models.q_learning.train
# Deep Q-Network (DQN)
python -m src.models.dqn.train
```
- **Q-learning:** Sparse Q-table over 34-feature observations, six action values per state, one table per cave. Bootstraps through timeouts (truncated) but not success/death (terminated).
- **DQN:** 34→64→64→6 MLP; training starts after 500 transitions, with 64-sample batches and target sync every 200 updates. Same timeout/terminal bootstrapping as Q-learning. Based on the [PyTorch DQN tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning).

Checkpoints and logs are under `src/outputs/`, for example:

- `q_learning_easy_cave.npz`
- `q_learning_easy_cave.csv`
- `dqn_easy_cave.pt`
- `dqn_easy_cave.csv`

## Policy Gradient, A2C, PPO (Sarah)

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
  - Inspiration from: [GeeksforGeeks](https://www.geeksforgeeks.org/machine-learning/actor-critic-algorithm-in-reinforcement-learning/) and [HuggingFace](https://huggingface.co/blog/deep-rl-a2c) for base implementation,  [Gymnasium](https://gymnasium.farama.org/v1.1.1/tutorials/gymnasium_basics/vector_envs_tutorial/) and [Medium article](https://shivang-ahd.medium.com/advantage-actor-critic-a2c-understanding-the-magic-of-reinforcement-learning-3515fce988a4) for learning about entropy.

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


## Model Evaluation

After training, evaluate all saved models on all three caves:

```sh
python -m src.evaluate
```

Runs 50 episodes for each of six agents on three caves (900 total) using existing checkpoints in fast simulation. Saves `src/outputs/evaluation_all_caves.json` (settings, checkpoint hashes, and metrics) and `src/outputs/evaluation_all_caves.csv` (one row per model/map pair).

Evaluation skips models with missing checkpoint files and prints the missing filenames. A2C requires both actor and critic weights.

## Running on Google Colab

For GPU training in `fast_sim` mode (no Java or CraftGround needed), install `requirements-colab.txt` and open `src/colab_train.ipynb` in Colab, or run from the terminal with `google-colab-cli` (one-time login via `colab whoami`). The helper defaults to a `T4` GPU (use `--gpu L4` for heavier runs) and syncs local `src/` edits and `src/outputs/` files:

```sh
python -m src.colab_runner up --gpu T4
python -m src.colab_runner run --module src.models.dqn.train
python -m src.colab_runner stop
```

Pass `--ephemeral` to `run` to auto-stop the VM when a job finishes, or `--drive-dir <folder>` to also back up `src/outputs/` to Google Drive.
